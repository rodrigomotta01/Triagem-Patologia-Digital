"""
filters.py — Pré-processador unificado (denoising espacial + normalização cromática).

`transform()` aceita EXCLUSIVAMENTE `np.ndarray (H, W, 3) uint8` (leitura 100% cega).
"""

from pathlib import Path
from typing import Optional, Sequence, Union
import numpy as np

from pathoshift.config import PreprocessConfig
from pathoshift.preprocessing.color_norm import CLAHELabNormalizer, ReinhardNormalizer
from pathoshift.utils.image_ops import bilateral_filter_rgb, median_filter_rgb


class ImagePreprocessor:
    """
    Cadeia reprodutível de PDI:
      1. Filtragem espacial (denoising): 'none' | 'bilateral' | 'median'
      2. Normalização cromática: 'none' | 'reinhard_naive' | 'reinhard_tissue_aware' | 'clahe_lab'
    """

    def __init__(self, config: Optional[PreprocessConfig] = None) -> None:
        self.config = config if config is not None else PreprocessConfig()
        self.color_normalizer: Optional[Union[ReinhardNormalizer, CLAHELabNormalizer]] = None
        self.is_fitted: bool = False

    def fit(
        self,
        train_images_or_paths: Sequence[Union[np.ndarray, str, Path]],
        seed: int = 42,
    ) -> "ImagePreprocessor":
        """Ajusta o normalizador de cor EXCLUSIVAMENTE sobre imagens de treinamento."""
        method = self.config.color_norm_method.strip().lower()

        if method == "none":
            self.color_normalizer = None
        elif method == "reinhard_naive":
            if len(train_images_or_paths) == 0:
                raise ValueError("Nenhuma imagem fornecida para fit() do Reinhard ingênuo.")
            norm = ReinhardNormalizer(tissue_aware=False)
            norm.fit(train_images_or_paths[0])
            self.color_normalizer = norm
        elif method == "reinhard_tissue_aware":
            norm = ReinhardNormalizer(
                tissue_aware=True,
                background_threshold=self.config.background_threshold,
                min_scale=self.config.reinhard_min_scale,
                max_scale=self.config.reinhard_max_scale,
            )
            norm.fit_from_images(
                train_images_or_paths,
                background_threshold=self.config.background_threshold,
                max_samples=self.config.reinhard_ref_samples,
                seed=seed,
            )
            self.color_normalizer = norm
        elif method == "clahe_lab":
            self.color_normalizer = CLAHELabNormalizer(
                clip_limit=self.config.clahe_clip_limit,
                tile_grid_size=self.config.clahe_tile_grid_size,
            )
        else:
            raise ValueError(f"color_norm_method desconhecido: '{self.config.color_norm_method}'")

        self.is_fitted = True
        return self

    def _apply_denoise(self, image_rgb: np.ndarray) -> np.ndarray:
        denoise = self.config.denoise_method.strip().lower()
        if denoise == "none":
            return image_rgb
        if denoise == "bilateral":
            return bilateral_filter_rgb(
                image_rgb,
                d=int(self.config.bilateral_d),
                sigma_color=float(self.config.bilateral_sigma_color),
                sigma_space=float(self.config.bilateral_sigma_space),
            )
        if denoise == "median":
            return median_filter_rgb(image_rgb, ksize=int(self.config.median_ksize))
        raise ValueError(f"denoise_method desconhecido: '{self.config.denoise_method}'")

    def transform(self, image_rgb: np.ndarray) -> np.ndarray:
        """Aplica denoising -> normalização cromática sobre um array puro RGB uint8."""
        if not self.is_fitted:
            raise RuntimeError("Execute ImagePreprocessor.fit() antes de chamar transform().")
        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("ImagePreprocessor.transform() aceita apenas np.ndarray RGB (H, W, 3).")

        out = self._apply_denoise(image_rgb)
        if self.color_normalizer is not None:
            out = self.color_normalizer.transform(out)
        elif out is image_rgb:
            out = image_rgb.copy()
        return out
