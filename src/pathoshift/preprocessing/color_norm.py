"""
color_norm.py — Normalização cromática histopatológica (Reinhard e CLAHE em CIELAB float32).

Opera em espaço CIELAB de precisão total (L* em [0, 100], a*,b* em [-128, 127]),
evitando quantização de 8 bits e garantindo portabilidade total entre sistemas.
Todas as funções `transform()` recebem EXCLUSIVAMENTE `np.ndarray` de pixels.
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image

from pathoshift.preprocessing.quality import detect_background
from pathoshift.utils.image_ops import clahe_lab_rgb, lab_to_rgb_u8, rgb_to_lab_f32


def _load_rgb_array(item: Union[np.ndarray, str, Path]) -> np.ndarray:
    """Converte caminho ou array em np.ndarray RGB uint8 (somente pixels)."""
    if isinstance(item, np.ndarray):
        arr = np.asarray(item, dtype=np.uint8)
    else:
        with Image.open(item) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Imagem deve ser RGB com 3 canais, recebeu shape={arr.shape}.")
    return arr


class ReinhardNormalizer:
    """
    Normalizador de cor baseado em estatísticas de média e desvio padrão no espaço CIELAB.
    Suporta modo ingênuo (Etapa 1) e modo aprimorado `tissue_aware` com clamping.
    """

    def __init__(
        self,
        tissue_aware: bool = True,
        background_threshold: float = 0.85,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
    ) -> None:
        self.tissue_aware = bool(tissue_aware)
        self.background_threshold = float(background_threshold)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.target_mean: Optional[np.ndarray] = None
        self.target_std: Optional[np.ndarray] = None
        self.n_reference_tiles: int = 0

    def fit(self, target_image: Union[np.ndarray, str, Path]) -> "ReinhardNormalizer":
        """Calcula estatísticas de cor a partir de uma única imagem (modo `reinhard_naive`)."""
        arr = _load_rgb_array(target_image)
        lab = rgb_to_lab_f32(arr)

        self.target_mean = lab.mean(axis=(0, 1))
        self.target_std = lab.std(axis=(0, 1))
        self.target_std = np.where(self.target_std < 1e-6, 1.0, self.target_std)
        self.n_reference_tiles = 1
        return self

    def fit_from_images(
        self,
        images_or_paths: Sequence[Union[np.ndarray, str, Path]],
        background_threshold: Optional[float] = None,
        max_samples: int = 200,
        seed: int = 42,
    ) -> "ReinhardNormalizer":
        """
        Estima a referência agregada (mediana de μ e σ em CIELAB) a partir de tiles
        válidos do conjunto de treino, filtrando fundo branco APENAS pelos pixels.
        """
        if len(images_or_paths) == 0:
            raise ValueError("Nenhuma imagem fornecida para ajustar ReinhardNormalizer.")

        bg_thresh = (
            self.background_threshold
            if background_threshold is None
            else float(background_threshold)
        )

        rng = np.random.default_rng(int(seed))
        indices = np.arange(len(images_or_paths))
        rng.shuffle(indices)

        means, stds = [], []
        fallback_means, fallback_stds = [], []

        for idx in indices:
            arr = _load_rgb_array(images_or_paths[int(idx)])
            lab = rgb_to_lab_f32(arr)
            is_bg, _ = detect_background(arr, threshold=bg_thresh)
            tile_mean = lab.mean(axis=(0, 1))
            tile_std = lab.std(axis=(0, 1))

            if len(fallback_means) < max_samples:
                fallback_means.append(tile_mean)
                fallback_stds.append(tile_std)

            if not is_bg:
                means.append(tile_mean)
                stds.append(tile_std)
                if len(means) >= max_samples:
                    break

        chosen_means = means if means else fallback_means
        chosen_stds = stds if stds else fallback_stds

        self.target_mean = np.median(np.stack(chosen_means, axis=0), axis=0).astype(np.float32)
        self.target_std = np.median(np.stack(chosen_stds, axis=0), axis=0).astype(np.float32)
        self.target_std = np.where(self.target_std < 1e-6, 1.0, self.target_std)
        self.n_reference_tiles = len(chosen_means)
        return self

    def transform(self, source_image: np.ndarray) -> np.ndarray:
        """Aplica a transferência estatística de cor em CIELAB sobre uma imagem RGB uint8."""
        if self.target_mean is None or self.target_std is None:
            raise RuntimeError("Execute fit() ou fit_from_images() antes de transform().")

        if source_image.ndim != 3 or source_image.shape[2] != 3:
            return source_image

        if self.tissue_aware:
            is_bg, _ = detect_background(source_image, threshold=self.background_threshold)
            if is_bg:
                return source_image.copy()

        lab = rgb_to_lab_f32(source_image)
        src_mean = lab.mean(axis=(0, 1))
        src_std = lab.std(axis=(0, 1))
        src_std = np.where(src_std < 1e-6, 1.0, src_std)

        scales = self.target_std / src_std
        if self.tissue_aware:
            scales = np.clip(scales, self.min_scale, self.max_scale)

        for i in range(3):
            lab[:, :, i] = (lab[:, :, i] - src_mean[i]) * scales[i] + self.target_mean[i]

        return lab_to_rgb_u8(lab)


class CLAHELabNormalizer:
    """Equalização adaptativa CLAHE no canal L* (CIELAB), 100% serializável."""

    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Union[int, Tuple[int, int]] = 8,
    ) -> None:
        self.clip_limit = float(clip_limit)
        if isinstance(tile_grid_size, int):
            self.tile_grid_size = (int(tile_grid_size), int(tile_grid_size))
        else:
            self.tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))

    def transform(self, source_image: np.ndarray) -> np.ndarray:
        if source_image.ndim != 3 or source_image.shape[2] != 3:
            return source_image
        return clahe_lab_rgb(
            source_image,
            clip_limit=self.clip_limit,
            tile_grid_size=self.tile_grid_size,
        )
