"""
classical.py — Modelo Clássico (StandardScaler + SVM RBF) e Bundle Unificado PathoShiftBundle.

GARANTIA DE COERÊNCIA DE CONFIANÇA:
No `SVC(probability=True)` do scikit-learn (calibração de Platt), `svm.predict()` e
`argmax(svm.predict_proba())` podem ocasionalmente divergir. Como o enunciado exige que
`confidence` seja a probabilidade da classe predita, `predict_with_confidence()` sempre
deriva ambos de `predict_proba()`:
  - `predicted_label = classes_[argmax(proba)]`
  - `confidence = clip(max(proba), 0.0, 1.0)`
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
import warnings

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pathoshift.config import ExperimentConfig, OFFICIAL_CLASSES
from pathoshift.features.extractor import extract_all_features
from pathoshift.preprocessing.filters import ImagePreprocessor

warnings.filterwarnings("ignore", category=FutureWarning)
logger = logging.getLogger(__name__)


class SVMBaseline:
    """Pipeline composto por padronização estatística (z-score) e classificador SVM."""

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        gamma: Union[str, float] = "scale",
        seed: int = 42,
    ) -> None:
        self.C = float(C)
        self.kernel = str(kernel)
        self.gamma = gamma
        self.seed = int(seed)

        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                C=self.C,
                kernel=self.kernel,
                gamma=self.gamma,
                probability=True,
                class_weight="balanced",
                random_state=self.seed,
                verbose=False,
            )),
        ])
        self.is_fitted = False

    @property
    def classes_(self) -> np.ndarray:
        """Retorna os nomes das classes aprendidas pelo estimador."""
        if not self.is_fitted:
            raise RuntimeError("O modelo ainda não foi treinado.")
        return self.pipeline.named_steps["svm"].classes_

    def fit(self, X: np.ndarray, y: Union[np.ndarray, List[str]]) -> "SVMBaseline":
        """Treina o classificador com matriz de características X (N, D) e rótulos y (N,)."""
        logger.info("Treinando SVM com %d amostras e %d características.", X.shape[0], X.shape[1])
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna probabilidades calibradas para cada classe (N, K)."""
        if not self.is_fitted:
            raise RuntimeError("O modelo precisa ser treinado antes de calcular probabilidades.")
        return self.pipeline.predict_proba(X)

    def predict_with_confidence(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Retorna `(predicted_labels, confidences, proba)` garantindo 100% de coerência:
        `predicted_label` é sempre a classe de maior probabilidade e `confidence` é a
        probabilidade dessa classe em `[0.0, 1.0]`.
        """
        proba = self.predict_proba(X)
        best_idx = np.argmax(proba, axis=1)
        predicted_labels = self.classes_[best_idx]
        confidences = np.clip(proba[np.arange(len(best_idx)), best_idx], 0.0, 1.0).astype(np.float64)
        return predicted_labels, confidences, proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediz a classe de maior probabilidade calibrada para cada amostra."""
        labels, _, _ = self.predict_with_confidence(X)
        return labels

    def save(self, path: Union[str, Path]) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out_path, compress=3)

    def load(self, path: Union[str, Path]) -> "SVMBaseline":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Arquivo de modelo não encontrado: {in_path}")
        self.pipeline = joblib.load(in_path)
        self.is_fitted = True
        return self


@dataclass
class PathoShiftBundle:
    """
    Artefato único e auto-contido serializado via joblib (< 25 MiB).
    Garante sincronia absoluta entre pré-processamento, extração de features e classificador.
    """
    model: SVMBaseline
    preprocessor: ImagePreprocessor
    config: ExperimentConfig
    class_names: Tuple[str, ...] = OFFICIAL_CLASSES
    environment_info: Dict[str, Any] = field(default_factory=dict)
    train_timing: Dict[str, Any] = field(default_factory=dict)

    def extract_features_from_pixels(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Pipeline pure-pixel: recebe APENAS `np.ndarray (H, W, 3) uint8`, aplica o
        pré-processador congelado e extrai o vetor de features com o `FeatureConfig` exato.
        """
        processed = self.preprocessor.transform(image_rgb)
        return extract_all_features(processed, cfg=self.config.features)

    def predict_pixels(self, image_rgb: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Prediz `(predicted_label, confidence, proba)` a partir exclusivamente dos pixels."""
        feat = self.extract_features_from_pixels(image_rgb).reshape(1, -1)
        labels, confs, proba = self.model.predict_with_confidence(feat)
        return str(labels[0]), float(confs[0]), proba[0]

    def save(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path, compress=3)
        logger.info("PathoShiftBundle salvo em %s (%.2f MiB)", out_path, out_path.stat().st_size / (1024 * 1024))
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PathoShiftBundle":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Bundle não encontrado: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls):
            raise TypeError(f"Arquivo '{in_path}' não é um PathoShiftBundle válido (recebeu {type(obj)}).")
        return obj
