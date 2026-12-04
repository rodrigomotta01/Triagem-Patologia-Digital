"""
Módulo de pré-processamento de imagens: controle de qualidade, normalização de cor e filtros espaciais.
"""

from .quality import (
    detect_background,
    assess_focus,
    estimate_noise_level,
    extract_quality_vector,
    quality_report,
)
from .color_norm import ReinhardNormalizer, CLAHELabNormalizer
from .filters import ImagePreprocessor

__all__ = [
    "detect_background",
    "assess_focus",
    "estimate_noise_level",
    "extract_quality_vector",
    "quality_report",
    "ReinhardNormalizer",
    "CLAHELabNormalizer",
    "ImagePreprocessor",
]
