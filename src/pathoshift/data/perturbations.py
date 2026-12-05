"""
perturbations.py — Motor determinístico de perturbações em memória para PathoShift-CRC.

Aplica estritamente em memória as 4 perturbações especificadas em `manifests/robustness.csv`,
sem jamais modificar ou gravar qualquer arquivo TIFF em disco:
  1. brightness_contrast (ex.: brightness=0.15;contrast=1.20)
  2. jpeg                (ex.: quality=35)
  3. gaussian_blur       (ex.: sigma=1.2)
  4. gaussian_noise      (ex.: stddev=12)

NOTA METODOLÓGICA:
O enunciado oficial fornece os nomes das perturbações, parâmetros e seeds, sem fixar
uma biblioteca única. As fórmulas implementadas abaixo são 100% determinísticas e
documentadas explicitamente no relatório técnico.
"""

import io
from typing import Dict, Union
import numpy as np
from PIL import Image

from pathoshift.utils.image_ops import gaussian_blur_rgb


def parse_parameters(param_str: Union[str, Dict[str, float], None]) -> Dict[str, float]:
    """
    Faz o parsing da string de parâmetros no formato 'chave=valor;chave2=valor2'.

    Args:
        param_str: String de parâmetros (ex.: 'brightness=0.15;contrast=1.20') ou dicionário.

    Returns:
        Dicionário {chave: float(valor)}.
    """
    if param_str is None:
        return {}
    if isinstance(param_str, dict):
        return {str(k).strip(): float(v) for k, v in param_str.items()}

    parsed: Dict[str, float] = {}
    text = str(param_str).strip()
    if not text:
        return parsed

    for token in text.split(";"):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Parâmetro malformado (esperado chave=valor): '{token}'")
        key, val = token.split("=", 1)
        parsed[key.strip()] = float(val.strip())
    return parsed


def apply_deterministic_perturbation(
    image_rgb: np.ndarray,
    perturbation: str,
    parameters: Union[str, Dict[str, float]],
    seed: int,
) -> np.ndarray:
    """
    Aplica uma perturbação determinística estritamente em memória sobre uma imagem RGB uint8.

    Esta função aceita APENAS pixels + especificação de perturbação (nunca path, image_id ou label)
    e retorna um novo array NumPy RGB uint8 sem alterar o array de entrada nem o disco.
    """
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb deve ser um np.ndarray RGB de formato (H, W, 3).")

    img = np.asarray(image_rgb, dtype=np.uint8)
    params = parse_parameters(parameters)
    kind = str(perturbation).strip().lower()

    if kind in ("", "none"):
        return img.copy()

    if kind == "brightness_contrast":
        brightness = float(params.get("brightness", 0.0))
        contrast = float(params.get("contrast", 1.0))
        arr = img.astype(np.float32)
        arr = contrast * (arr - 127.5) + 127.5 + brightness * 255.0
        return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)

    if kind == "jpeg":
        quality = int(round(float(params.get("quality", 35))))
        quality = max(1, min(100, quality))
        buf = io.BytesIO()
        # Pillow opera nativamente em RGB, evitando troca RGB<->BGR
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()

    if kind == "gaussian_blur":
        sigma = float(params.get("sigma", 1.2))
        return gaussian_blur_rgb(img, sigma=sigma)

    if kind == "gaussian_noise":
        stddev = float(params.get("stddev", 12.0))
        if stddev <= 0.0:
            return img.copy()
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(loc=0.0, scale=stddev, size=img.shape)
        noisy = img.astype(np.float32) + noise.astype(np.float32)
        return np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8)

    raise ValueError(f"Perturbação desconhecida: '{perturbation}'")
