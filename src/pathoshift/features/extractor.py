"""
extractor.py — Extração de características (features) artesanais para classificação clássica.

COMPOSIÇÃO DO VETOR DE FEATURES BASE (129 DIMENSÕES):
1. HISTOGRAMA DE COR HSV (96 valores):
   - Canal H (Hue): intervalo completo normalizado [0, 1] (equivalente a [0, 180] no OpenCV
     quando `fix_hue_range=True`, eliminando os ~30% de bins vazios da Etapa 1).
   - Canais S e V: intervalo completo [0, 1].
2. TEXTURA POR LOCAL BINARY PATTERN — LBP UNIFORME (26 valores):
   - R=3, P=24, method='uniform', histograma normalizado de 26 bins.
3. ESTATÍSTICAS GLOBAIS E ENTROPIA (7 valores):
   - Média e desvio padrão para cada canal R, G, B (6 valores).
   - Entropia de Shannon da imagem em escala de cinza (1 valor).

Todas as funções aceitam EXCLUSIVAMENTE `np.ndarray` de pixels.
"""

from typing import Optional
import numpy as np
from skimage.feature import local_binary_pattern
from scipy.stats import entropy

from pathoshift.config import FeatureConfig
from pathoshift.preprocessing.quality import extract_quality_vector
from pathoshift.utils.image_ops import rgb_to_gray_u8, rgb_to_hsv_f32, rgb_to_lab_f32


def extract_color_histogram(
    image: np.ndarray,
    bins: int = 32,
    fix_hue_range: bool = True,
) -> np.ndarray:
    """
    Extrai o histograma de cores no espaço HSV (3 * bins dimensões, normalizado L1).

    Quando `fix_hue_range=True`, usa todo o espectro [0, 1] para Hue (equivalente ao
    [0, 180] corrigido). Quando `fix_hue_range=False`, emula o intervalo [0, 256/180]
    da Etapa 1 onde ~30% dos bins superiores do Hue ficavam vazios.
    """
    hsv = rgb_to_hsv_f32(image)
    features = []

    for channel in range(3):
        if channel == 0 and not fix_hue_range:
            # Emula o bug legado da Etapa 1: Hue em [0, 180) fatiado em [0, 256)
            data = hsv[:, :, 0] * 180.0
            hist, _ = np.histogram(data.ravel(), bins=bins, range=(0.0, 256.0))
        else:
            hist, _ = np.histogram(hsv[:, :, channel].ravel(), bins=bins, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum
        features.append(hist)

    return np.concatenate(features).astype(np.float32)


def extract_lbp_features(
    image: np.ndarray,
    radius: int = 3,
    n_points: int = 24,
    bins: int = 26,
) -> np.ndarray:
    """Extrai descritores de microtextura utilizando Local Binary Pattern (LBP uniforme)."""
    gray = rgb_to_gray_u8(image)
    lbp = local_binary_pattern(gray, P=n_points, R=radius, method="uniform")

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=bins,
        range=(0, n_points + 2),
        density=True,
    )
    return hist.astype(np.float32)


def extract_global_stats(image: np.ndarray) -> np.ndarray:
    """Calcula médias, desvios padrões por canal RGB (6) e entropia de Shannon em cinza (1)."""
    stats = []
    for c in range(3):
        channel_data = image[:, :, c].astype(np.float32)
        stats.append(float(channel_data.mean()))
        stats.append(float(channel_data.std()))

    gray = rgb_to_gray_u8(image)
    hist_gray, _ = np.histogram(gray, bins=256, range=(0, 256), density=True)
    shannon_entropy = float(entropy(hist_gray + 1e-12, base=2))
    stats.append(shannon_entropy)

    return np.array(stats, dtype=np.float32)


def extract_lab_stats(image: np.ndarray) -> np.ndarray:
    """Calcula média e desvio padrão dos 3 canais no espaço CIELAB (6 valores)."""
    lab = rgb_to_lab_f32(image)
    stats = []
    for c in range(3):
        stats.append(float(lab[:, :, c].mean()))
        stats.append(float(lab[:, :, c].std()))
    return np.array(stats, dtype=np.float32)


def extract_all_features(
    image: np.ndarray,
    cfg: Optional[FeatureConfig] = None,
    hsv_bins: int = 32,
    fix_hue_range: bool = True,
    lbp_radius: int = 3,
    lbp_n_points: int = 24,
    lbp_bins: int = 26,
    include_quality_features: bool = False,
    include_lab_stats: bool = False,
) -> np.ndarray:
    """Gera o vetor completo de características para uma imagem RGB uint8."""
    if cfg is not None:
        hsv_bins = cfg.hsv_bins
        fix_hue_range = cfg.fix_hue_range
        lbp_radius = cfg.lbp_radius
        lbp_n_points = cfg.lbp_n_points
        lbp_bins = cfg.lbp_bins
        include_quality_features = cfg.include_quality_features
        include_lab_stats = cfg.include_lab_stats

    parts = [
        extract_color_histogram(image, bins=hsv_bins, fix_hue_range=fix_hue_range),
        extract_lbp_features(image, radius=lbp_radius, n_points=lbp_n_points, bins=lbp_bins),
        extract_global_stats(image),
    ]
    if include_quality_features:
        parts.append(extract_quality_vector(image))
    if include_lab_stats:
        parts.append(extract_lab_stats(image))

    return np.concatenate(parts).astype(np.float32)
