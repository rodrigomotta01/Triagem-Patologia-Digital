"""
error_analysis.py — Análise qualitativa e galerias visuais de acertos, falhas e robustez.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_errors(
    y_true: Union[np.ndarray, Sequence[str]],
    y_pred: Union[np.ndarray, Sequence[str]],
    y_proba: Optional[np.ndarray] = None,
    confidences: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Identifica todos os índices das amostras classificadas incorretamente."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    error_mask = y_true_arr != y_pred_arr
    error_indices = np.where(error_mask)[0]

    result: Dict[str, Any] = {
        "total_amostras": int(len(y_true_arr)),
        "total_erros": int(error_mask.sum()),
        "taxa_erro": round(float(error_mask.mean()), 4) if len(y_true_arr) else 0.0,
        "indices_erros": error_indices.tolist(),
        "piores_erros": [],
    }

    confs_arr: Optional[np.ndarray] = None
    if confidences is not None:
        confs_arr = np.asarray(confidences, dtype=np.float64)
    elif y_proba is not None:
        confs_arr = np.asarray(y_proba, dtype=np.float64).max(axis=1)

    if confs_arr is not None and len(error_indices) > 0:
        error_confs = confs_arr[error_mask]
        result["confianca_media_erros"] = round(float(error_confs.mean()), 4)
        result["erros_alta_confianca_acima_80pct"] = int((error_confs >= 0.80).sum())
        result["erros_alta_confianca_acima_90pct"] = int((error_confs >= 0.90).sum())

        order = np.argsort(-error_confs)
        worst_sorted = error_indices[order]
        result["piores_erros"] = [
            {
                "indice": int(idx),
                "rotulo_real": str(y_true_arr[idx]),
                "rotulo_predito": str(y_pred_arr[idx]),
                "confianca": round(float(confs_arr[idx]), 4),
            }
            for idx in worst_sorted[:20]
        ]

    return result


def find_success_and_error_cases(
    image_ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    baseline_pred: Optional[Sequence[str]] = None,
    max_per_group: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Seleciona casos representativos de:
      - `successes`: acertos com maior confiança (diversificados por classe)
      - `errors`: falhas com maior confiança (pior calibração/confusão)
      - `recovered`: casos em que Baseline errou e Proposta acertou
      - `regressed`: casos em que Baseline acertou e Proposta errou
    """
    confs = np.asarray(confidences, dtype=np.float64)
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    def _make_item(idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "index": int(idx),
            "image_id": str(image_ids[idx]),
            "y_true": str(y_t[idx]),
            "y_pred": str(y_p[idx]),
            "confidence": round(float(confs[idx]), 4),
        }
        if baseline_pred is not None:
            item["baseline_pred"] = str(baseline_pred[idx])
        return item

    # Acertos diversificados por classe
    ok_indices = np.where(y_t == y_p)[0]
    ok_order = ok_indices[np.argsort(-confs[ok_indices])]
    successes: List[Dict[str, Any]] = []
    seen_cls_ok = set()
    for idx in ok_order:
        cls_name = str(y_t[idx])
        if cls_name not in seen_cls_ok:
            successes.append(_make_item(int(idx)))
            seen_cls_ok.add(cls_name)
        if len(successes) >= max_per_group:
            break
    if len(successes) < max_per_group:
        chosen = {x["index"] for x in successes}
        for idx in ok_order:
            if int(idx) not in chosen:
                successes.append(_make_item(int(idx)))
                if len(successes) >= max_per_group:
                    break

    # Falhas de alta confiança (diversificadas por par real->pred)
    err_indices = np.where(y_t != y_p)[0]
    err_order = err_indices[np.argsort(-confs[err_indices])]
    errors: List[Dict[str, Any]] = []
    seen_pairs = set()
    for idx in err_order:
        pair = (str(y_t[idx]), str(y_p[idx]))
        if pair not in seen_pairs:
            errors.append(_make_item(int(idx)))
            seen_pairs.add(pair)
        if len(errors) >= max_per_group:
            break
    if len(errors) < max_per_group:
        chosen = {x["index"] for x in errors}
        for idx in err_order:
            if int(idx) not in chosen:
                errors.append(_make_item(int(idx)))
                if len(errors) >= max_per_group:
                    break

    recovered: List[Dict[str, Any]] = []
    regressed: List[Dict[str, Any]] = []
    if baseline_pred is not None:
        y_b = np.asarray(baseline_pred)
        rec_idx = np.where((y_b != y_t) & (y_p == y_t))[0]
        rec_order = rec_idx[np.argsort(-confs[rec_idx])]
        recovered = [_make_item(int(i)) for i in rec_order[:max_per_group]]

        reg_idx = np.where((y_b == y_t) & (y_p != y_t))[0]
        reg_order = reg_idx[np.argsort(-confs[reg_idx])]
        regressed = [_make_item(int(i)) for i in reg_order[:max_per_group]]

    return {
        "successes": successes,
        "errors": errors,
        "recovered": recovered,
        "regressed": regressed,
    }


def plot_error_examples(
    images: Sequence[np.ndarray],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Optional[Sequence[float]] = None,
    save_path: Optional[Union[str, Path]] = None,
    max_examples: int = 16,
) -> None:
    """Renderiza grid ilustrativo de falhas de classificação."""
    n = min(len(images), max_examples)
    if n == 0:
        return

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.9 * rows))
    axes_list = np.atleast_1d(axes).ravel().tolist()

    for i in range(n):
        ax = axes_list[i]
        ax.imshow(images[i])
        title_text = f"Real: {y_true[i]}\nPred: {y_pred[i]}"
        if confidences is not None and i < len(confidences):
            title_text += f" ({confidences[i]:.1%})"
        ax.set_title(title_text, fontsize=9, color="darkred", weight="bold")
        ax.axis("off")

    for j in range(n, len(axes_list)):
        axes_list[j].axis("off")

    plt.suptitle("Galeria de Amostras com Falha de Classificação", fontsize=13, weight="bold", y=0.99)
    plt.tight_layout()

    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_success_and_error_gallery(
    success_images: Sequence[np.ndarray],
    success_meta: Sequence[Dict[str, Any]],
    error_images: Sequence[np.ndarray],
    error_meta: Sequence[Dict[str, Any]],
    save_path: Union[str, Path],
    title: str = "Exemplos Visuais: Acertos (topo) e Falhas (base)",
) -> None:
    """
    Gera galeria combinada de ACERTOS e FALHAS conforme exigido na Seção 4 item 6 do enunciado.
    """
    n_ok = min(len(success_images), 4)
    n_err = min(len(error_images), 4)
    cols = max(n_ok, n_err, 1)

    fig, axes = plt.subplots(2, cols, figsize=(3.6 * cols, 7.2))
    if cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i in range(cols):
        ax_ok = axes[0, i]
        if i < n_ok:
            m = success_meta[i]
            ax_ok.imshow(success_images[i])
            pert = f"\n[{m['perturbation']}]" if m.get("perturbation") else ""
            ax_ok.set_title(
                f"ACERTO | Real: {m['y_true']}\nPred: {m['y_pred']} ({m['confidence']:.1%}){pert}",
                fontsize=9,
                color="darkgreen",
                weight="bold",
            )
        ax_ok.axis("off")

        ax_err = axes[1, i]
        if i < n_err:
            m = error_meta[i]
            ax_err.imshow(error_images[i])
            pert = f"\n[{m['perturbation']}]" if m.get("perturbation") else ""
            ax_err.set_title(
                f"FALHA | Real: {m['y_true']}\nPred: {m['y_pred']} ({m['confidence']:.1%}){pert}",
                fontsize=9,
                color="darkred",
                weight="bold",
            )
        ax_err.axis("off")

    plt.suptitle(title, fontsize=13, weight="bold", y=0.99)
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_visual_comparison(
    rows_data: Sequence[Dict[str, Any]],
    save_path: Union[str, Path],
    title: str = "Comparação Visual de Robustez: Original → Perturbada → Pré-processada (E4)",
) -> None:
    """
    Plota grade com 3 colunas por amostra:
      1. Imagem original limpa (`validation.csv`)
      2. Imagem perturbada (`robustness.csv`)
      3. Imagem após PDI da proposta (`bilateral` + `reinhard_tissue_aware`)
    Cada entrada em `rows_data` contém:
      `clean`, `perturbed`, `preprocessed`, `perturbation`, `y_true`, `pred_baseline`, `pred_proposal`.
    """
    n = len(rows_data)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original (Validação)", "Perturbada (Robustez)", "Após PDI (Proposta E4)"]
    for c_idx, ct in enumerate(col_titles):
        axes[0, c_idx].set_title(ct, fontsize=11, weight="bold", pad=8)

    for r_idx, row in enumerate(rows_data):
        axes[r_idx, 0].imshow(row["clean"])
        axes[r_idx, 0].set_ylabel(
            f"{row['perturbation']}\nReal: {row['y_true']}",
            fontsize=9.5,
            weight="bold",
        )
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])

        axes[r_idx, 1].imshow(row["perturbed"])
        b_ok = row["pred_baseline"] == row["y_true"]
        axes[r_idx, 1].set_xlabel(
            f"Baseline E0: {row['pred_baseline']} ({'OK' if b_ok else 'ERRO'})",
            fontsize=9,
            color="darkgreen" if b_ok else "darkred",
            weight="bold",
        )
        axes[r_idx, 1].set_xticks([])
        axes[r_idx, 1].set_yticks([])

        axes[r_idx, 2].imshow(row["preprocessed"])
        p_ok = row["pred_proposal"] == row["y_true"]
        axes[r_idx, 2].set_xlabel(
            f"Proposta E4: {row['pred_proposal']} ({'OK' if p_ok else 'ERRO'})",
            fontsize=9,
            color="darkgreen" if p_ok else "darkred",
            weight="bold",
        )
        axes[r_idx, 2].set_xticks([])
        axes[r_idx, 2].set_yticks([])

    plt.suptitle(title, fontsize=13, weight="bold", y=0.995)
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
