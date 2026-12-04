"""
image_ops.py — Operações portáveis de PDI (NumPy + SciPy + scikit-image).

Centraliza conversões de espaço de cor (RGB -> Gray, RGB <-> CIELAB em float32 sem
quantização de 8 bits, RGB -> HSV em [0, 1]), filtragem gaussiana, Laplaciano, filtro
bilateral preservador de bordas e CLAHE, eliminando dependência de bibliotecas gráficas X11/Qt.
"""

from typing import Tuple
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, laplace, median_filter
from skimage.color import lab2rgb, rgb2hsv, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_bilateral


def rgb_to_gray_u8(image_rgb: np.ndarray) -> np.ndarray:
    """Converte RGB uint8 (H, W, 3) para luminância ITU-R BT.601 uint8 (H, W)."""
    arr = image_rgb.astype(np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return np.clip(np.rint(gray), 0.0, 255.0).astype(np.uint8)


def rgb_to_lab_f32(image_rgb: np.ndarray) -> np.ndarray:
    """Converte RGB uint8 para CIELAB float32 (L* em [0, 100], a*,b* em [-128, 127])."""
    return rgb2lab(image_rgb).astype(np.float32)


def lab_to_rgb_u8(image_lab: np.ndarray) -> np.ndarray:
    """Converte CIELAB float32 de volta para RGB uint8 com clamping seguro."""
    import warnings
    lab = image_lab.astype(np.float32).copy()
    lab[:, :, 0] = np.clip(lab[:, :, 0], 0.0, 100.0)
    lab[:, :, 1] = np.clip(lab[:, :, 1], -128.0, 127.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2], -128.0, 127.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rgb = lab2rgb(lab)
    return np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def rgb_to_hsv_f32(image_rgb: np.ndarray) -> np.ndarray:
    """Converte RGB uint8 para HSV float32 com H, S, V em [0.0, 1.0]."""
    return rgb2hsv(image_rgb).astype(np.float32)


def gaussian_blur_rgb(image_rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Aplica desfoque gaussiano isotrópico por canal sobre RGB uint8."""
    if sigma <= 0.0:
        return image_rgb.copy()
    out = gaussian_filter(image_rgb.astype(np.float32), sigma=(sigma, sigma, 0.0), mode="reflect")
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def bilateral_filter_rgb(
    image_rgb: np.ndarray,
    d: int = 5,
    sigma_color: float = 35.0,
    sigma_space: float = 35.0,
) -> np.ndarray:
    """Filtro bilateral preservador de bordas em RGB uint8."""
    win_size = int(d) if int(d) >= 3 else 5
    if win_size % 2 == 0:
        win_size += 1
    out = denoise_bilateral(
        image_rgb.astype(np.float32) / 255.0,
        win_size=win_size,
        sigma_color=float(sigma_color) / 255.0,
        sigma_spatial=float(sigma_space),
        channel_axis=-1,
    )
    return np.clip(np.rint(out * 255.0), 0.0, 255.0).astype(np.uint8)


def median_filter_rgb(image_rgb: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Filtro de mediana espacial por canal sobre RGB uint8."""
    k = int(ksize)
    if k % 2 == 0:
        k += 1
    out = median_filter(image_rgb, size=(k, k, 1), mode="reflect")
    return out.astype(np.uint8)


def clahe_lab_rgb(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Aplica CLAHE no canal L* (CIELAB) e reconverte para RGB uint8."""
    lab = rgb_to_lab_f32(image_rgb)
    l_norm = np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0)
    h, w = l_norm.shape
    kh = max(8, h // max(1, tile_grid_size[0]))
    kw = max(8, w // max(1, tile_grid_size[1]))
    # Converte escala OpenCV (~2.0) para escala normalizada do skimage (~0.02)
    sk_clip = float(np.clip(clip_limit / 100.0, 0.005, 0.1))
    l_eq = equalize_adapthist(l_norm, kernel_size=(kh, kw), clip_limit=sk_clip)
    lab[:, :, 0] = np.clip(l_eq * 100.0, 0.0, 100.0)
    return lab_to_rgb_u8(lab)


def laplacian_f64(gray_u8: np.ndarray) -> np.ndarray:
    """Operador Laplaciano 4-conectado em float64."""
    return laplace(gray_u8.astype(np.float64), mode="reflect")


def convolve_2d_f64(gray_u8: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolução 2D em float64 para estimador de ruído de Immerkaer."""
    return convolve(gray_u8.astype(np.float64), kernel, mode="reflect")
