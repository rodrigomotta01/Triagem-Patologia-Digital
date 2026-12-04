"""
Módulo de manipulação de dados somente leitura, streaming e perturbações determinísticas.
"""

from .loader import (
    TrainRecord,
    InferenceRecord,
    read_image_rgb,
    load_train_manifest,
    load_inference_manifest,
    load_evaluation_ground_truth,
    load_pixel_array_for_record,
    iter_manifest_images,
    validate_official_package,
)
from .perturbations import parse_parameters, apply_deterministic_perturbation

__all__ = [
    "TrainRecord",
    "InferenceRecord",
    "read_image_rgb",
    "load_train_manifest",
    "load_inference_manifest",
    "load_evaluation_ground_truth",
    "load_pixel_array_for_record",
    "iter_manifest_images",
    "validate_official_package",
    "parse_parameters",
    "apply_deterministic_perturbation",
]
