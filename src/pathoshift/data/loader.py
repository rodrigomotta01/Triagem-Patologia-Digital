"""
loader.py — Leitura somente leitura, streaming e isolamento anti-vazamento do PathoShift-CRC.

PRINCÍPIOS DE SEGURANÇA CONTRA VAZAMENTO:
1. Acesso 100% somente leitura aos arquivos do dataset oficial (`data/pathoshift-crc/`).
2. `load_train_manifest()` aceita EXCLUSIVAMENTE `train.csv` (rejeita paths contendo
   `validation` ou `robustness` e exige `split == "train"` em todas as linhas).
3. `load_inference_manifest()` descarta imediatamente qualquer coluna `label` e retorna
   objetos `InferenceRecord` que NÃO possuem atributo de rótulo.
4. `read_image_rgb()` converte o TIFF em um array puro `np.ndarray (H, W, 3) uint8`,
   removendo 100% dos metadados/tags de arquivo antes de qualquer processamento.
5. `iter_manifest_images()` opera em streaming para manter pico de RAM baixo.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Any, Union
import csv
import logging

import numpy as np
from PIL import Image

from pathoshift.config import OFFICIAL_CLASSES
from pathoshift.data.perturbations import apply_deterministic_perturbation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainRecord:
    """Registro de treinamento (usado exclusivamente com train.csv)."""
    image_id: str
    image_path: str
    abs_path: Path
    label: str
    split: str


@dataclass(frozen=True)
class InferenceRecord:
    """
    Registro de inferência cega — estruturalmente SEM coluna `label`.
    Os campos de perturbação existem apenas para gerar os pixels perturbados em memória
    e nunca devem ser passados ao pré-processador ou ao classificador.
    """
    image_id: str
    image_path: str
    abs_path: Path
    perturbation: Optional[str] = None
    parameters: Optional[str] = None
    seed: Optional[int] = None


def read_image_rgb(path: Union[str, Path]) -> np.ndarray:
    """
    Lê uma imagem em modo somente leitura e retorna array NumPy puro RGB uint8 (H, W, 3).
    Lança exceção em caso de ausência ou corrupção (nunca silencia erros na inferência).
    """
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {img_path}")

    try:
        with Image.open(img_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    except Exception as exc:
        raise ValueError(f"Falha ao ler imagem '{img_path}': {exc}") from exc

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Imagem '{img_path}' não é RGB de 3 canais (shape={arr.shape}).")
    return arr


def _read_csv_rows(csv_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """Lê CSV de forma robusta a quebras de linha Windows/CRLF/CRCRLF e BOM UTF-8."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Manifesto CSV não encontrado: {csv_path}")

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        text = f.read().replace("\r\n", "\n").replace("\r", "\n")

    lines = [line for line in text.split("\n") if line.strip() != ""]
    if not lines:
        raise ValueError(f"Manifesto CSV vazio: {csv_path}")

    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise ValueError(f"Manifesto CSV sem cabeçalho: {csv_path}")

    headers = [h.strip() for h in reader.fieldnames]
    rows: List[Dict[str, str]] = []
    for raw_row in reader:
        cleaned = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k is not None}
        rows.append(cleaned)
    return headers, rows


def resolve_dataset_dir(dataset_dir: Union[str, Path]) -> Path:
    """
    Resolve automaticamente a pasta raiz efetiva do pacote PathoShift-CRC
    (contendo `manifests/` e `NCT-CRC-HE-100K-NONORM/`), aceitando tanto
    `data/pathoshift-crc` quanto `data/PathoShift-CRC-kit` (incluindo o subdiretório
    `PathoShift-CRC-images/` extraído do kit oficial).
    """
    p = Path(dataset_dir)

    def _is_full_root(d: Path) -> bool:
        return (d / "manifests" / "train.csv").exists() and (d / "NCT-CRC-HE-100K-NONORM").exists()

    if _is_full_root(p):
        return p

    nested = p / "PathoShift-CRC-images"
    if _is_full_root(nested):
        return nested

    if p.exists():
        return p

    parent = p.parent
    candidates = [
        parent / "pathoshift-crc",
        parent / "pathoshift-crc" / "PathoShift-CRC-images",
        parent / "PathoShift-CRC-kit" / "PathoShift-CRC-images",
        parent / "PathoShift-CRC-kit",
    ]
    for cand in candidates:
        if _is_full_root(cand):
            return cand
    for cand in candidates:
        if (cand / "manifests" / "train.csv").exists():
            return cand
    return p


def _resolve_image_path(dataset_dir: Path, rel_path: str) -> Path:
    """Resolve caminho relativo de imagem de forma portável (Windows/Linux)."""
    norm_rel = rel_path.replace("\\", "/")
    candidate = dataset_dir / norm_rel
    if candidate.exists():
        return candidate
    nested_candidate = dataset_dir / "PathoShift-CRC-images" / norm_rel
    if nested_candidate.exists():
        return nested_candidate
    p_direct = Path(norm_rel)
    if p_direct.is_absolute() and p_direct.exists():
        return p_direct
    raise FileNotFoundError(
        f"Arquivo de imagem '{rel_path}' não encontrado em '{dataset_dir}'."
    )


def load_train_manifest(
    train_csv: Union[str, Path],
    dataset_dir: Union[str, Path],
    allowed_classes: Sequence[str] = OFFICIAL_CLASSES,
) -> List[TrainRecord]:
    """
    Carrega EXCLUSIVAMENTE o manifesto de treinamento (`train.csv`).

    Guardrails anti-vazamento:
    - Rejeita qualquer caminho cujo nome contenha 'validation' ou 'robustness'.
    - Exige que todas as linhas possuam `split == "train"`.
    - Exige que todos os rótulos pertençam às 9 classes oficiais.
    """
    csv_path = Path(train_csv)
    root_dir = Path(dataset_dir)
    if not csv_path.is_absolute() and not csv_path.exists():
        csv_path = root_dir / csv_path

    lower_name = csv_path.name.lower()
    if "validation" in lower_name or "robustness" in lower_name:
        raise ValueError(
            f"ANTI-LEAKAGE: Treinamento bloqueado para '{csv_path.name}'. "
            "Use exclusivamente 'manifests/train.csv'."
        )

    headers, rows = _read_csv_rows(csv_path)
    required = {"image_id", "image_path", "label", "split"}
    missing = required - set(headers)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes em '{csv_path}': {sorted(missing)}")

    allowed_set = set(allowed_classes)
    records: List[TrainRecord] = []
    seen_ids = set()

    for idx, row in enumerate(rows, start=2):
        split_val = row["split"]
        if split_val != "train":
            raise ValueError(
                f"ANTI-LEAKAGE: Linha {idx} de '{csv_path}' possui split='{split_val}' "
                "(esperado exclusivamente 'train')."
            )
        label_val = row["label"]
        if label_val not in allowed_set:
            raise ValueError(
                f"Rótulo inválido na linha {idx} de '{csv_path}': '{label_val}'."
            )
        image_id = row["image_id"]
        if image_id in seen_ids:
            raise ValueError(f"image_id duplicado no treino: '{image_id}'.")
        seen_ids.add(image_id)

        rel_path = row["image_path"]
        abs_path = _resolve_image_path(root_dir, rel_path)
        records.append(
            TrainRecord(
                image_id=image_id,
                image_path=rel_path,
                abs_path=abs_path,
                label=label_val,
                split=split_val,
            )
        )

    return records


def load_inference_manifest(
    csv_path: Union[str, Path],
    dataset_dir: Union[str, Path],
    robustness: Optional[bool] = None,
) -> List[InferenceRecord]:
    """
    Carrega manifesto para inferência 100% cega.

    - DESCARTA imediatamente qualquer coluna `label` (não armazena em memória).
    - Funciona igualmente bem se a coluna `label` não existir no CSV.
    - Preserva o `image_id` exato (incluindo o prefixo `robust_`) e a ordem original.
    """
    manifest_path = Path(csv_path)
    root_dir = Path(dataset_dir)
    if not manifest_path.is_absolute() and not manifest_path.exists():
        manifest_path = root_dir / manifest_path

    headers, rows = _read_csv_rows(manifest_path)
    header_set = set(headers)

    if "image_id" not in header_set:
        raise ValueError(f"Coluna obrigatória 'image_id' ausente em '{manifest_path}'.")

    has_pert_cols = {"source_image_path", "perturbation", "parameters", "seed"}.issubset(header_set)
    if robustness is None:
        is_robust = has_pert_cols
    else:
        is_robust = bool(robustness)
        if is_robust and not has_pert_cols:
            raise ValueError(
                f"Modo robustness=True exige colunas source_image_path, perturbation, parameters e seed em '{manifest_path}'."
            )

    if not is_robust and "image_path" not in header_set:
        raise ValueError(f"Coluna obrigatória 'image_path' ausente em '{manifest_path}'.")

    records: List[InferenceRecord] = []
    seen_ids = set()

    for idx, row in enumerate(rows, start=2):
        # NOTA DE SEGURANÇA: row.get("label") NUNCA é lido nem armazenado aqui.
        image_id = row["image_id"]
        if not image_id:
            raise ValueError(f"image_id vazio na linha {idx} de '{manifest_path}'.")
        if image_id in seen_ids:
            raise ValueError(f"image_id duplicado no manifesto '{manifest_path}': '{image_id}'.")
        seen_ids.add(image_id)

        rel_path = row["source_image_path"] if is_robust else row["image_path"]
        abs_path = _resolve_image_path(root_dir, rel_path)

        if is_robust:
            records.append(
                InferenceRecord(
                    image_id=image_id,
                    image_path=rel_path,
                    abs_path=abs_path,
                    perturbation=row["perturbation"],
                    parameters=row["parameters"],
                    seed=int(row["seed"]),
                )
            )
        else:
            records.append(
                InferenceRecord(
                    image_id=image_id,
                    image_path=rel_path,
                    abs_path=abs_path,
                )
            )

    return records


def load_evaluation_ground_truth(manifest_csv: Union[str, Path]) -> Dict[str, Dict[str, str]]:
    """
    Lê rótulos verdadeiros e metadados de perturbação SOMENTE após a inferência estar concluída,
    para gerar métricas locais, análise de erros e gráficos por perturbação.
    """
    manifest_path = Path(manifest_csv)
    headers, rows = _read_csv_rows(manifest_path)
    if "image_id" not in headers or "label" not in headers:
        raise ValueError(f"Manifesto de avaliação '{manifest_path}' deve conter 'image_id' e 'label'.")

    gt: Dict[str, Dict[str, str]] = {}
    for row in rows:
        gt[row["image_id"]] = {
            "label": row["label"],
            "perturbation": row.get("perturbation", ""),
            "parameters": row.get("parameters", ""),
            "seed": row.get("seed", ""),
            "image_path": row.get("source_image_path") or row.get("image_path", ""),
            "source_image_id": row.get("source_image_id", row["image_id"]),
        }
    return gt


def load_pixel_array_for_record(
    record: Union[TrainRecord, InferenceRecord],
    apply_perturbation: bool = False,
) -> np.ndarray:
    """
    Carrega exclusivamente a matriz de pixels RGB uint8 (H, W, 3) de um registro.
    Se `apply_perturbation=True` e o registro possuir especificação de perturbação,
    aplica a perturbação determinística em memória e retorna apenas os pixels resultantes.
    """
    img = read_image_rgb(record.abs_path)
    if (
        apply_perturbation
        and isinstance(record, InferenceRecord)
        and record.perturbation is not None
    ):
        img = apply_deterministic_perturbation(
            img,
            perturbation=record.perturbation,
            parameters=record.parameters or "",
            seed=int(record.seed if record.seed is not None else 0),
        )
    return img


def iter_manifest_images(
    records: Sequence[Union[TrainRecord, InferenceRecord]],
    apply_perturbation: bool = False,
) -> Iterator[np.ndarray]:
    """
    Gerador em streaming que entrega exclusivamente arrays RGB uint8 (H, W, 3),
    mantendo o pico de memória RAM baixo (< 400 MB).
    """
    for rec in records:
        yield load_pixel_array_for_record(rec, apply_perturbation=apply_perturbation)


def validate_official_package(
    dataset_dir: Union[str, Path],
    expected_size: int = 224,
    check_all_images: bool = True,
) -> Dict[str, Any]:
    """
    Auditoria somente leitura da integridade do pacote oficial PathoShift-CRC.
    """
    root = resolve_dataset_dir(dataset_dir)
    manifests_dir = root / "manifests"

    required_files = [
        manifests_dir / "train.csv",
        manifests_dir / "validation.csv",
        manifests_dir / "robustness.csv",
        manifests_dir / "labels.csv",
    ]
    missing_files = [str(p) for p in required_files if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"Arquivos obrigatórios ausentes no pacote: {missing_files}")

    evaluator_path = root / "evaluate_pathoshift_crc.mjs"

    train_records = load_train_manifest(manifests_dir / "train.csv", root)
    val_headers, val_rows = _read_csv_rows(manifests_dir / "validation.csv")
    rob_headers, rob_rows = _read_csv_rows(manifests_dir / "robustness.csv")
    _, lbl_rows = _read_csv_rows(manifests_dir / "labels.csv")

    train_ids = {r.image_id for r in train_records}
    val_ids = {r["image_id"] for r in val_rows}
    rob_ids = {r["image_id"] for r in rob_rows}
    rob_src_ids = {r["source_image_id"] for r in rob_rows}

    overlap_train_val = len(train_ids & val_ids)
    overlap_train_rob = len(train_ids & rob_src_ids)
    rob_outside_val = len(rob_src_ids - val_ids)

    train_class_counts: Dict[str, int] = {c: 0 for c in OFFICIAL_CLASSES}
    for r in train_records:
        train_class_counts[r.label] = train_class_counts.get(r.label, 0) + 1

    val_class_counts: Dict[str, int] = {c: 0 for c in OFFICIAL_CLASSES}
    for r in val_rows:
        val_class_counts[r["label"]] = val_class_counts.get(r["label"], 0) + 1

    pert_counts: Dict[str, int] = {}
    for r in rob_rows:
        p = r["perturbation"]
        pert_counts[p] = pert_counts.get(p, 0) + 1

    dimensions = set()
    corrupted: List[str] = []
    checked_images = 0

    if check_all_images:
        unique_paths = [r.abs_path for r in train_records] + [
            _resolve_image_path(root, r["image_path"]) for r in val_rows
        ]
        for img_path in unique_paths:
            try:
                with Image.open(img_path) as img:
                    dimensions.add(img.size)
                checked_images += 1
            except Exception:
                corrupted.append(str(img_path))

    return {
        "dataset_dir": str(root.resolve()),
        "evaluator_present": evaluator_path.exists(),
        "train_count": len(train_records),
        "validation_count": len(val_rows),
        "robustness_count": len(rob_rows),
        "labels_count": len(lbl_rows),
        "unique_robustness_ids": len(rob_ids),
        "overlap_train_validation": overlap_train_val,
        "overlap_train_robustness_source": overlap_train_rob,
        "robustness_source_outside_validation": rob_outside_val,
        "train_class_counts": train_class_counts,
        "validation_class_counts": val_class_counts,
        "perturbation_counts": pert_counts,
        "checked_images": checked_images,
        "dimensions": [list(d) for d in sorted(dimensions)],
        "expected_size_ok": (
            not check_all_images
            or dimensions == {(expected_size, expected_size)}
        ),
        "corrupted_count": len(corrupted),
        "corrupted": corrupted[:20],
        "validation_headers": val_headers,
        "robustness_headers": rob_headers,
    }


# ---------------------------------------------------------------------------
# Funções legadas da Etapa 1 explicitamente bloqueadas no protocolo oficial
# ---------------------------------------------------------------------------

def load_images_and_labels(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(
        "DEPRECIADO (Etapa 1): load_images_and_labels() foi desativado no protocolo "
        "PathoShift-CRC. Use load_train_manifest() ou load_inference_manifest()."
    )


def split_dataset(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(
        "DEPRECIADO (Etapa 1): split_dataset() foi desativado no protocolo "
        "PathoShift-CRC. As partições oficiais são definidas por train.csv e validation.csv."
    )
