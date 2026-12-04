"""
config.py — Configuração centralizada do pipeline PathoShift-CRC (2026/2).

POR QUE USAR UM ARQUIVO DE CONFIGURAÇÃO?
- Reprodutibilidade: toda configuração fica registrada em formato YAML.
- Facilidade: permite alterar pré-processamento e ablações sem modificar o código-fonte.
- Rastreabilidade: cada execução salva a configuração utilizada junto ao bundle e aos resultados.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple, Union
import yaml

OFFICIAL_CLASSES: Tuple[str, ...] = (
    "ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"
)


@dataclass
class DataConfig:
    """Configurações relacionadas ao pacote oficial PathoShift-CRC."""
    dataset_dir: str = "./data/pathoshift-crc"
    train_csv: str = "manifests/train.csv"
    validation_csv: str = "manifests/validation.csv"
    robustness_csv: str = "manifests/robustness.csv"
    labels_csv: str = "manifests/labels.csv"
    image_size: int = 224
    classes: Tuple[str, ...] = OFFICIAL_CLASSES


@dataclass
class PreprocessConfig:
    """Configurações de pré-processamento (PDI) e controle de qualidade."""
    # Normalização de cor: 'none' | 'reinhard_naive' | 'reinhard_tissue_aware' | 'clahe_lab'
    color_norm_method: str = "reinhard_tissue_aware"
    reinhard_ref_samples: int = 200
    reinhard_max_scale: float = 2.0
    reinhard_min_scale: float = 0.5
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8

    # Filtragem espacial (denoising): 'none' | 'bilateral' | 'median'
    denoise_method: str = "none"
    bilateral_d: int = 5
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    median_ksize: int = 3

    # Limiares de controle de qualidade (baseados exclusivamente em pixels)
    background_threshold: float = 0.85
    blur_threshold: float = 100.0


@dataclass
class FeatureConfig:
    """Configurações dos extratores de features manuais."""
    hsv_bins: int = 32                 # Bins por canal no histograma HSV (32 * 3 = 96 features)
    fix_hue_range: bool = True         # True usa [0, 180] para Hue no OpenCV; False reproduz Etapa 1
    lbp_radius: int = 3                # Raio do operador LBP (Local Binary Pattern)
    lbp_n_points: int = 24             # Número de pontos vizinhos no LBP
    lbp_bins: int = 26                 # Bins no histograma LBP (uniform patterns)
    include_quality_features: bool = False  # +2 dims: white_ratio e log1p(laplacian_var)
    include_lab_stats: bool = False         # +6 dims: média e std em CIELAB


@dataclass
class ModelConfig:
    """Configurações do classificador SVM clássico fixado a priori."""
    svm_C: float = 1.0                 # Fixado a priori para ablação justa
    svm_kernel: str = "rbf"            # Kernel RBF
    svm_gamma: Union[str, float] = "scale"


@dataclass
class RuntimeConfig:
    """Restrições de execução CPU-only conforme Seção 11.4 do enunciado."""
    n_jobs: int = 4                    # Respeita ambiente mínimo de 4 cores CPU
    max_inference_seconds: int = 600   # Limite oficial de 10 minutos por manifesto


@dataclass
class ExperimentConfig:
    """Configuração global de um experimento no pipeline PathoShift-CRC."""
    seed: int = 42
    experiment_name: str = "e4_proposal_full"
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output_dir: str = "./outputs"
    models_dir: str = "./models"

    def to_dict(self) -> dict:
        """Converte a configuração para dicionário compatível com YAML/JSON."""
        d = asdict(self)
        d["data"]["classes"] = list(self.data.classes)
        return d

    def save(self, path: Union[str, Path]) -> None:
        """Salva a configuração atual em um arquivo YAML limpo."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Carrega a configuração a partir de um arquivo YAML."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        data_dict = dict(raw.get("data", {}))
        if "classes" in data_dict and isinstance(data_dict["classes"], list):
            data_dict["classes"] = tuple(data_dict["classes"])

        data_cfg = DataConfig(**data_dict)
        preprocess_cfg = PreprocessConfig(**raw.get("preprocess", {}))
        features_cfg = FeatureConfig(**raw.get("features", {}))
        model_cfg = ModelConfig(**raw.get("model", {}))
        runtime_cfg = RuntimeConfig(**raw.get("runtime", {}))

        return cls(
            seed=int(raw.get("seed", 42)),
            experiment_name=str(raw.get("experiment_name", "e4_proposal_full")),
            data=data_cfg,
            preprocess=preprocess_cfg,
            features=features_cfg,
            model=model_cfg,
            runtime=runtime_cfg,
            output_dir=str(raw.get("output_dir", "./outputs")),
            models_dir=str(raw.get("models_dir", "./models")),
        )
