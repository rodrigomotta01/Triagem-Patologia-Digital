"""
metrics.py — Avaliação quantitativa, contrato CSV oficial e integração com evaluate_pathoshift_crc.mjs.
"""

import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pathoshift.config import OFFICIAL_CLASSES


def compute_metrics(
    y_true: Union[np.ndarray, Sequence[str]],
    y_pred: Union[np.ndarray, Sequence[str]],
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Calcula acurácia, F1-macro, métricas por classe e matriz de confusão."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if class_names is None:
        classes = sorted(list(set(y_true_arr).union(set(y_pred_arr))))
    else:
        classes = list(class_names)

    metrics: Dict[str, Any] = {
        "samples": int(len(y_true_arr)),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 6),
        "f1_macro": round(float(f1_score(y_true_arr, y_pred_arr, labels=classes, average="macro", zero_division=0)), 6),
        "f1_weighted": round(float(f1_score(y_true_arr, y_pred_arr, labels=classes, average="weighted", zero_division=0)), 6),
        "precision_macro": round(float(precision_score(y_true_arr, y_pred_arr, labels=classes, average="macro", zero_division=0)), 6),
        "recall_macro": round(float(recall_score(y_true_arr, y_pred_arr, labels=classes, average="macro", zero_division=0)), 6),
    }

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=classes,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    for c in classes:
        if c in report:
            per_class_metrics[c] = {
                "precision": round(float(report[c]["precision"]), 6),
                "recall": round(float(report[c]["recall"]), 6),
                "f1": round(float(report[c]["f1-score"]), 6),
                "support": int(report[c]["support"]),
            }
    metrics["per_class"] = per_class_metrics

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=classes)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["classes"] = classes

    if y_proba is not None:
        try:
            auc = roc_auc_score(
                y_true_arr,
                y_proba,
                labels=classes,
                multi_class="ovr",
                average="macro",
            )
            metrics["roc_auc_macro"] = round(float(auc), 6)
        except Exception:
            pass

    return metrics


def export_predictions_csv(
    image_ids: Sequence[str],
    predicted_labels: Sequence[str],
    confidences: Sequence[float],
    output_path: Union[str, Path],
    allowed_classes: Sequence[str] = OFFICIAL_CLASSES,
    expected_ids: Optional[Sequence[str]] = None,
) -> Path:
    """
    Exporta predições no contrato oficial exato do PathoShift-CRC:
      - UTF-8 sem BOM, sem índice, cabeçalho `image_id,predicted_label,confidence`
      - Valida classes permitidas, confiança finita em [0.0, 1.0], ausência de duplicatas
        e correspondência exata com `expected_ids` (quando fornecido).
    """
    n = len(image_ids)
    if len(predicted_labels) != n or len(confidences) != n:
        raise ValueError(
            f"Tamanhos incompatíveis ao exportar CSV: ids={n}, labels={len(predicted_labels)}, confs={len(confidences)}."
        )

    allowed_set = set(allowed_classes)
    seen = set()

    for idx, (img_id, label, conf) in enumerate(zip(image_ids, predicted_labels, confidences)):
        if not str(img_id).strip():
            raise ValueError(f"image_id vazio na posição {idx}.")
        if img_id in seen:
            raise ValueError(f"image_id duplicado ao exportar CSV: '{img_id}'.")
        seen.add(img_id)

        if str(label) not in allowed_set:
            raise ValueError(f"predicted_label inválido na posição {idx}: '{label}'.")

        c_val = float(conf)
        if not math.isfinite(c_val) or c_val < 0.0 or c_val > 1.0:
            raise ValueError(f"confidence fora de [0.0, 1.0] ou não finito na posição {idx}: {conf}.")

    if expected_ids is not None:
        exp_set = set(expected_ids)
        if len(expected_ids) != n or seen != exp_set:
            raise ValueError(
                f"Conjunto de image_id não coincide com o manifesto de entrada (esperado {len(expected_ids)}, obtido {n})."
            )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image_id", "predicted_label", "confidence"])
        for img_id, label, conf in zip(image_ids, predicted_labels, confidences):
            writer.writerow([str(img_id), str(label), f"{float(conf):.6f}"])

    return out_file


def load_predictions_csv(csv_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Lê um CSV de predições no contrato oficial."""
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "image_id": row["image_id"].strip(),
                "predicted_label": row["predicted_label"].strip(),
                "confidence": float(row["confidence"]),
            })
    return rows


def compute_robustness_summary(
    val_metrics: Dict[str, Any],
    rob_metrics: Dict[str, Any],
    rob_gt_by_id: Dict[str, Dict[str, str]],
    rob_pred_by_id: Dict[str, str],
    class_names: Sequence[str] = OFFICIAL_CLASSES,
) -> Dict[str, Any]:
    """
    Calcula queda de F1-macro (ΔF1-macro = F1_val - F1_rob), queda por classe
    e desempenho desagregado por tipo de perturbação.
    """
    val_f1 = float(val_metrics["f1_macro"])
    rob_f1 = float(rob_metrics["f1_macro"])
    delta_f1 = val_f1 - rob_f1
    rel_drop_pct = (delta_f1 / val_f1 * 100.0) if val_f1 > 0 else 0.0

    val_acc = float(val_metrics["accuracy"])
    rob_acc = float(rob_metrics["accuracy"])

    # Queda por classe (compatível com formato local `per_class` e oficial `by_class`)
    val_cls = val_metrics.get("by_class") or val_metrics.get("per_class") or {}
    rob_cls = rob_metrics.get("by_class") or rob_metrics.get("per_class") or {}
    per_class_drop: Dict[str, Dict[str, float]] = {}
    for c in class_names:
        v_c = float(val_cls.get(c, {}).get("f1", val_cls.get(c, {}).get("f1_score", 0.0)))
        r_c = float(rob_cls.get(c, {}).get("f1", rob_cls.get(c, {}).get("f1_score", 0.0)))
        per_class_drop[c] = {
            "val_f1": round(v_c, 6),
            "rob_f1": round(r_c, 6),
            "delta_f1": round(v_c - r_c, 6),
        }

    # Desagregação por perturbação
    grouped: Dict[str, Dict[str, List[str]]] = {}
    for img_id, info in rob_gt_by_id.items():
        if img_id not in rob_pred_by_id:
            continue
        pert = info.get("perturbation", "unknown") or "unknown"
        if pert not in grouped:
            grouped[pert] = {"y_true": [], "y_pred": []}
        grouped[pert]["y_true"].append(info["label"])
        grouped[pert]["y_pred"].append(rob_pred_by_id[img_id])

    by_perturbation: Dict[str, Dict[str, Any]] = {}
    for pert, data in sorted(grouped.items()):
        m = compute_metrics(data["y_true"], data["y_pred"], class_names=class_names)
        by_perturbation[pert] = {
            "samples": m["samples"],
            "accuracy": m["accuracy"],
            "f1_macro": m["f1_macro"],
            "delta_f1_vs_val": round(val_f1 - float(m["f1_macro"]), 6),
        }

    return {
        "validation_accuracy": round(val_acc, 6),
        "robustness_accuracy": round(rob_acc, 6),
        "delta_accuracy": round(val_acc - rob_acc, 6),
        "validation_f1_macro": round(val_f1, 6),
        "robustness_f1_macro": round(rob_f1, 6),
        "delta_f1_macro": round(delta_f1, 6),
        "relative_f1_drop_pct": round(rel_drop_pct, 3),
        "per_class_drop": per_class_drop,
        "by_perturbation": by_perturbation,
    }


def run_official_evaluator(
    evaluator_mjs: Union[str, Path],
    manifest_csv: Union[str, Path],
    predictions_csv: Union[str, Path],
    output_json: Union[str, Path],
) -> Dict[str, Any]:
    """
    Invoca o avaliador oficial `evaluate_pathoshift_crc.mjs` via Node.js e retorna o JSON gerado.
    """
    eval_path = Path(evaluator_mjs)
    if not eval_path.exists():
        raise FileNotFoundError(f"Avaliador oficial não encontrado: {eval_path}")

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "node",
        str(eval_path),
        "--manifest",
        str(manifest_csv),
        "--predictions",
        str(predictions_csv),
        "--output",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(
            f"Avaliador oficial falhou (exit {res.returncode}):\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )

    with open(out_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_confusion_matrix(
    y_true: Union[np.ndarray, Sequence[str]],
    y_pred: Union[np.ndarray, Sequence[str]],
    class_names: Sequence[str],
    save_path: Optional[Union[str, Path]] = None,
    normalize: bool = True,
    title: Optional[str] = None,
) -> None:
    """Plota e salva matriz de confusão com mapa de calor."""
    cm = confusion_matrix(y_true, y_pred, labels=list(class_names))

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_data = cm.astype(float) / row_sums
        fmt = ".2f"
        default_title = "Matriz de Confusão Normalizada"
    else:
        cm_data = cm
        fmt = "d"
        default_title = "Matriz de Confusão (Contagem Absoluta)"

    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    sns.heatmap(
        cm_data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        cbar=True,
        vmin=0.0 if normalize else None,
        vmax=1.0 if normalize else None,
        ax=ax,
    )

    ax.set_title(title or default_title, fontsize=13, pad=12, weight="bold")
    ax.set_xlabel("Classe Predita", fontsize=11, labelpad=8)
    ax.set_ylabel("Classe Verdadeira", fontsize=11, labelpad=8)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")

    plt.close(fig)


def save_metrics(metrics: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """Exporta dicionário de métricas em formato JSON UTF-8."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
