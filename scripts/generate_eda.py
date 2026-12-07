"""
generate_eda.py — Análise Exploratória de Dados (EDA) estritamente sobre `manifests/train.csv`.

Gera estatísticas de cor, brilho, proporção de fundo (`white_ratio`), foco (`laplacian_var`)
e ruído estimado, além de figuras para o relatório (mosaico das 9 classes + distribuições
de qualidade/cor por classe + ilustração antes/depois do pré-processamento).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pathoshift.config import OFFICIAL_CLASSES, PreprocessConfig
from pathoshift.data.loader import load_train_manifest, read_image_rgb, resolve_dataset_dir
from pathoshift.preprocessing.filters import ImagePreprocessor
from pathoshift.preprocessing.quality import assess_focus, detect_background, estimate_noise_level


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera EDA somente sobre manifests/train.csv.")
    parser.add_argument("--dataset-dir", default="./data/pathoshift-crc")
    parser.add_argument("--output-dir", default="./outputs")
    parser.add_argument("--samples-per-class", type=int, default=150, help="Amostras por classe para estatísticas EDA")
    args = parser.parse_args()

    ds_dir = resolve_dataset_dir(args.dataset_dir)
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_train_manifest(ds_dir / "manifests" / "train.csv", ds_dir)
    by_class: Dict[str, List] = {c: [] for c in OFFICIAL_CLASSES}
    for r in train_records:
        by_class[r.label].append(r)

    rng = np.random.default_rng(42)
    eda_stats: Dict[str, Dict] = {}

    # 1. Mosaico 3x3 com 1 exemplo representativo de cada uma das 9 classes (somente train.csv)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for idx, cls in enumerate(OFFICIAL_CLASSES):
        ax = axes[idx // 3, idx % 3]
        recs = by_class[cls]
        sample_img = read_image_rgb(recs[0].abs_path)
        ax.imshow(sample_img)
        _, wr = detect_background(sample_img)
        _, fv = assess_focus(sample_img)
        ax.set_title(f"{cls} (n={len(recs)})\nbranco={wr:.0%}, foco={fv:.0f}", fontsize=9.5, weight="bold")
        ax.axis("off")

        # Estatísticas em amostra estratificada de train.csv
        n_samp = min(args.samples_per_class, len(recs))
        chosen = rng.choice(len(recs), size=n_samp, replace=False)
        white_ratios, focus_vars, noise_sigmas, means_rgb = [], [], [], []
        for i in chosen:
            arr = read_image_rgb(recs[int(i)].abs_path)
            _, wr_i = detect_background(arr)
            _, fv_i = assess_focus(arr)
            ns_i = estimate_noise_level(arr)
            white_ratios.append(wr_i)
            focus_vars.append(fv_i)
            noise_sigmas.append(ns_i)
            means_rgb.append(arr.mean(axis=(0, 1)))
        mean_rgb_cls = np.mean(means_rgb, axis=0)
        eda_stats[cls] = {
            "train_count": len(recs),
            "sample_size": int(n_samp),
            "white_ratio_mean": round(float(np.mean(white_ratios)), 4),
            "white_ratio_std": round(float(np.std(white_ratios)), 4),
            "pct_flagged_background_85": round(float(np.mean(np.array(white_ratios) >= 0.85) * 100.0), 2),
            "focus_var_median": round(float(np.median(focus_vars)), 2),
            "noise_sigma_median": round(float(np.median(noise_sigmas)), 3),
            "mean_rgb": [round(float(x), 1) for x in mean_rgb_cls],
        }

    plt.suptitle("PathoShift-CRC (train.csv): Exemplos das 9 Classes Histopatológicas (224×224)", fontsize=12.5, weight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_classes_mosaic.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Gráfico de proporção de fundo branco e nitidez (Laplaciano) por classe
    cls_list = list(OFFICIAL_CLASSES)
    wr_vals = [eda_stats[c]["white_ratio_mean"] * 100.0 for c in cls_list]
    fv_vals = [eda_stats[c]["focus_var_median"] for c in cls_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    ax1.bar(cls_list, wr_vals, color="#4299e1")
    ax1.axhline(85.0, color="#e53e3e", linestyle="--", linewidth=1.3, label="Limiar proteção fundo (85%)")
    ax1.set_ylabel("Pixels quase brancos >= 220 (%)")
    ax1.set_title("Fração Média de Fundo Branco por Classe (train.csv)", weight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(cls_list, fv_vals, color="#38a169")
    ax2.set_ylabel("Variância do Laplaciano (mediana)")
    ax2.set_title("Nitidez / Alta Frequência por Classe (train.csv)", weight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(fig_dir / "eda_quality_by_class.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Ilustração didática: Original vs Reinhard Ingênuo vs Reinhard Tissue-Aware + Bilateral
    # Mostra claramente o bug da Etapa 1 em BACK e ADI e a correção da Proposta E4!
    train_paths = [r.abs_path for r in train_records]
    prep_naive = ImagePreprocessor(PreprocessConfig(color_norm_method="reinhard_naive", denoise_method="none")).fit(train_paths, seed=42)
    prep_e4 = ImagePreprocessor(PreprocessConfig(color_norm_method="reinhard_tissue_aware", denoise_method="bilateral")).fit(train_paths, seed=42)

    demo_classes = ["BACK", "ADI", "TUM", "LYM"]
    fig, axes = plt.subplots(len(demo_classes), 3, figsize=(9.5, 3.0 * len(demo_classes)))
    headers = ["Original (train.csv)", "E1: Reinhard Ingênuo (Etapa 1)", "E4: Bilateral + Reinhard Tissue-Aware"]
    for c_i, h in enumerate(headers):
        axes[0, c_i].set_title(h, fontsize=10.5, weight="bold")

    for r_i, cls in enumerate(demo_classes):
        img = read_image_rgb(by_class[cls][0].abs_path)
        axes[r_i, 0].imshow(img)
        axes[r_i, 0].set_ylabel(cls, fontsize=11, weight="bold")
        axes[r_i, 1].imshow(prep_naive.transform(img))
        axes[r_i, 2].imshow(prep_e4.transform(img))
        for c_i in range(3):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    plt.suptitle("Efeito Visual do Pré-processamento: Proteção de Fundo em BACK/ADI e Padronização em Tecido", fontsize=11.5, weight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(fig_dir / "pdi_before_after_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with open(out_dir / "eda_train_stats.json", "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2, ensure_ascii=False)
    print(f"[+] EDA concluída (somente train.csv). Estatísticas em {out_dir / 'eda_train_stats.json'}")


if __name__ == "__main__":
    main()
