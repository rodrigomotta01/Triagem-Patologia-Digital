"""
quality.py — Controle de qualidade e detecção de artefatos em imagens microscópicas.

Todas as funções recebem EXCLUSIVAMENTE `np.ndarray` de pixels (leitura 100% cega).
"""

from typing import Tuple, Dict, Any
import numpy as np

from pathoshift.utils.image_ops import convolve_2d_f64, laplacian_f64, rgb_to_gray_u8


def detect_background(
    image: np.ndarray,
    threshold: float = 0.85,
    white_pixel_val: int = 220,
) -> Tuple[bool, float]:
    """
    Detecta se uma imagem é predominantemente fundo (vidro sem tecido),
    exclusivamente a partir dos pixels.
    """
    if image is None or image.size == 0:
        return True, 1.0

    gray = rgb_to_gray_u8(image)
    white_pixels = int(np.sum(gray >= white_pixel_val))
    white_ratio = float(white_pixels) / float(gray.size)
    return white_ratio >= threshold, white_ratio


def assess_focus(
    image: np.ndarray,
    threshold: float = 100.0,
) -> Tuple[bool, float]:
    """Avalia a nitidez do foco utilizando a variância do operador Laplaciano."""
    if image is None or image.size == 0:
        return False, 0.0

    gray = rgb_to_gray_u8(image)
    laplacian = laplacian_f64(gray)
    variance = float(laplacian.var())
    return variance >= threshold, variance


def estimate_noise_level(image: np.ndarray) -> float:
    """Estimador rápido do desvio padrão de ruído gaussiano (Immerkaer, 1996)."""
    if image is None or image.size == 0:
        return 0.0

    gray = rgb_to_gray_u8(image)
    h, w = gray.shape
    if h <= 2 or w <= 2:
        return 0.0
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64)
    conv = convolve_2d_f64(gray, kernel)
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def extract_quality_vector(image: np.ndarray) -> np.ndarray:
    """Retorna vetor numérico [white_ratio, log1p(laplacian_variance)] baseado apenas em pixels."""
    _, white_ratio = detect_background(image)
    _, focus_var = assess_focus(image)
    return np.array([white_ratio, float(np.log1p(max(0.0, focus_var)))], dtype=np.float32)


def quality_report(image: np.ndarray) -> Dict[str, Any]:
    """Gera relatório descritivo completo com métricas de qualidade para inspeção/EDA."""
    is_bg, bg_ratio = detect_background(image)
    is_foc, foc_var = assess_focus(image)
    noise_est = estimate_noise_level(image)

    return {
        "shape": list(image.shape),
        "is_background": bool(is_bg),
        "background_ratio": round(float(bg_ratio), 4),
        "is_in_focus": bool(is_foc),
        "focus_variance": round(float(foc_var), 2),
        "estimated_noise_sigma": round(float(noise_est), 3),
        "mean_rgb": image.mean(axis=(0, 1)).round(2).tolist(),
        "std_rgb": image.std(axis=(0, 1)).round(2).tolist(),
    }
