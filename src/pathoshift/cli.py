"""
cli.py — Interface de Linha de Comando (CLI) oficial do PathoShift-CRC (2026/2).

COMANDOS SUPORTADOS (cross-platform via `python -m pathoshift ...`):
  python -m pathoshift describe
  python -m pathoshift verify            --dataset-dir <dir>
  python -m pathoshift train             --config <yaml> [--dataset-dir <dir>] [--output-bundle <joblib>]
  python -m pathoshift infer             --bundle <joblib> --manifest <csv> --dataset-dir <dir> --output <csv> [--robustness]
  python -m pathoshift compare-val       --configs <y1> <y2> ... [--proposal e4_proposal_full] [--baseline e0_baseline_raw]
  python -m pathoshift evaluate-final    --frozen <freeze_record.json> --dataset-dir <dir>
  python -m pathoshift validate-official --evaluator <mjs> --manifest <csv> --predictions <csv> --output <json>
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathoshift.config import ExperimentConfig, OFFICIAL_CLASSES
from pathoshift.data.loader import (
    InferenceRecord,
    TrainRecord,
    load_evaluation_ground_truth,
    load_inference_manifest,
    load_pixel_array_for_record,
    load_train_manifest,
    read_image_rgb,
    resolve_dataset_dir,
    validate_official_package,
)
from pathoshift.evaluation.error_analysis import (
    find_errors,
    find_success_and_error_cases,
    plot_robustness_visual_comparison,
    plot_success_and_error_gallery,
)
from pathoshift.evaluation.metrics import (
    compute_metrics,
    compute_robustness_summary,
    export_predictions_csv,
    load_predictions_csv,
    plot_confusion_matrix,
    run_official_evaluator,
    save_metrics,
)
from pathoshift.features.extractor import extract_all_features
from pathoshift.models.classical import PathoShiftBundle, SVMBaseline
from pathoshift.preprocessing.filters import ImagePreprocessor
from pathoshift.utils.reproducibility import (
    get_environment_info,
    get_git_commit,
    set_seed,
    sha256_file,
)
from pathoshift.utils.timing import ExecutionTimer


# ---------------------------------------------------------------------------
# Worker pure-pixel para extração paralela determinística (preserva ordem)
# ---------------------------------------------------------------------------

_WORKER_PREPROCESSOR: Optional[ImagePreprocessor] = None
_WORKER_FEAT_CFG: Any = None
UnionRecord = Any


def _init_feature_worker(preprocessor: ImagePreprocessor, feat_cfg: Any) -> None:
    global _WORKER_PREPROCESSOR, _WORKER_FEAT_CFG
    _WORKER_PREPROCESSOR = preprocessor
    _WORKER_FEAT_CFG = feat_cfg


def _extract_record_worker(item: Tuple[UnionRecord, bool]) -> np.ndarray:
    """
    Lê os pixels (e aplica perturbação em memória se indicado) e passa
    EXCLUSIVAMENTE o `np.ndarray` de pixels ao pré-processador e extrator.
    """
    record, apply_pert = item
    pixels = load_pixel_array_for_record(record, apply_perturbation=apply_pert)
    assert _WORKER_PREPROCESSOR is not None
    processed = _WORKER_PREPROCESSOR.transform(pixels)
    return extract_all_features(processed, cfg=_WORKER_FEAT_CFG)


def extract_features_streaming(
    records: Sequence[UnionRecord],
    preprocessor: ImagePreprocessor,
    feat_cfg: Any,
    apply_perturbation: bool = False,
    n_jobs: int = 4,
    desc: str = "Extraindo features",
) -> np.ndarray:
    """
    Extrai matriz de características (N, D) em streaming (pico de RAM baixo),
    preservando 100% da ordem determinística dos registros de entrada.
    """
    n = len(records)
    if n == 0:
        raise ValueError("Lista de registros vazia para extração de features.")

    workers = max(1, min(int(n_jobs), os.cpu_count() or 1))
    use_parallel = workers > 1 and n >= 32

    feats: List[np.ndarray] = []
    if use_parallel:
        items = [(rec, apply_perturbation) for rec in records]
        chunksize = max(1, min(32, n // (workers * 4) + 1))
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_feature_worker,
                initargs=(preprocessor, feat_cfg),
            ) as ex:
                for vec in tqdm(
                    ex.map(_extract_record_worker, items, chunksize=chunksize),
                    total=n,
                    desc=desc,
                ):
                    feats.append(vec)
        except (OSError, PermissionError):
            # Fallback portável (ex.: Android sem /dev/shm): NumPy/SciPy/Cython liberam o GIL
            def _thread_worker(rec_item: Tuple[UnionRecord, bool]) -> np.ndarray:
                r, ap = rec_item
                pixels = load_pixel_array_for_record(r, apply_perturbation=ap)
                processed = preprocessor.transform(pixels)
                return extract_all_features(processed, cfg=feat_cfg)

            feats = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for vec in tqdm(ex.map(_thread_worker, items), total=n, desc=desc):
                    feats.append(vec)
    else:
        for rec in tqdm(records, total=n, desc=desc):
            pixels = load_pixel_array_for_record(rec, apply_perturbation=apply_perturbation)
            processed = preprocessor.transform(pixels)
            feats.append(extract_all_features(processed, cfg=feat_cfg))

    return np.asarray(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Funções centrais reutilizáveis (train / infer)
# ---------------------------------------------------------------------------

def run_training(
    cfg: ExperimentConfig,
    dataset_dir_override: Optional[str] = None,
    output_bundle_path: Optional[str] = None,
) -> Tuple[PathoShiftBundle, Path, Dict[str, Any]]:
    """
    Treina um experimento EXCLUSIVAMENTE sobre `manifests/train.csv` e salva o `PathoShiftBundle`.
    """
    set_seed(cfg.seed)
    timer = ExecutionTimer()

    dataset_dir = resolve_dataset_dir(dataset_dir_override or cfg.data.dataset_dir)
    train_csv = dataset_dir / cfg.data.train_csv

    with timer.measure("1_carregar_manifesto_treino"):
        train_records: List[TrainRecord] = load_train_manifest(
            train_csv, dataset_dir, allowed_classes=cfg.data.classes
        )

    preprocessor = ImagePreprocessor(cfg.preprocess)
    with timer.measure("2_fit_preprocessador"):
        # Passa somente os caminhos do train.csv; filtragem de fundo ocorre apenas por pixels
        train_paths = [r.abs_path for r in train_records]
        preprocessor.fit(train_paths, seed=cfg.seed)

    with timer.measure("3_extracao_features_treino"):
        X_train = extract_features_streaming(
            train_records,
            preprocessor=preprocessor,
            feat_cfg=cfg.features,
            apply_perturbation=False,
            n_jobs=cfg.runtime.n_jobs,
            desc=f"Treino [{cfg.experiment_name}]",
        )
        y_train = [r.label for r in train_records]

    model = SVMBaseline(
        C=cfg.model.svm_C,
        kernel=cfg.model.svm_kernel,
        gamma=cfg.model.svm_gamma,
        seed=cfg.seed,
    )
    with timer.measure("4_treinamento_svm"):
        model.fit(X_train, y_train)

    env_info = get_environment_info()
    timing_summary = timer.summary()

    bundle = PathoShiftBundle(
        model=model,
        preprocessor=preprocessor,
        config=cfg,
        class_names=tuple(cfg.data.classes),
        environment_info=env_info,
        train_timing=timing_summary,
    )

    bundle_path = (
        Path(output_bundle_path)
        if output_bundle_path
        else Path(cfg.models_dir) / f"{cfg.experiment_name}.joblib"
    )
    bundle.save(bundle_path)

    meta = {
        "experiment_name": cfg.experiment_name,
        "train_samples": len(train_records),
        "feature_dim": int(X_train.shape[1]),
        "bundle_path": str(bundle_path),
        "bundle_size_mib": round(bundle_path.stat().st_size / (1024 * 1024), 4),
        "train_timing": timing_summary,
        "environment": env_info,
    }
    out_meta = Path(cfg.output_dir) / f"train_{cfg.experiment_name}.json"
    save_metrics(meta, out_meta)
    return bundle, bundle_path, meta


def run_blind_inference(
    bundle_or_path: Any,
    manifest_csv: Union[str, Path],
    dataset_dir: Union[str, Path],
    output_csv: Union[str, Path],
    robustness: Optional[bool] = None,
    n_jobs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Executa inferência 100% CEGA (pure-pixel):
      - `load_inference_manifest()` descarta a coluna `label` imediatamente;
      - Perturbações (quando presentes) são aplicadas apenas para gerar os pixels em memória
        e descartadas antes do pré-processador e do classificador;
      - `image_id` só é reagrupado com `(predicted_label, confidence)` na escrita do CSV.
    """
    bundle = (
        bundle_or_path
        if isinstance(bundle_or_path, PathoShiftBundle)
        else PathoShiftBundle.load(bundle_or_path)
    )

    t0 = time.perf_counter()
    resolved_ds_dir = resolve_dataset_dir(dataset_dir)
    manifest_path = Path(manifest_csv)
    if not manifest_path.exists():
        cand_manifest = resolved_ds_dir / "manifests" / manifest_path.name
        if cand_manifest.exists():
            manifest_path = cand_manifest
    records: List[InferenceRecord] = load_inference_manifest(
        manifest_path, resolved_ds_dir, robustness=robustness
    )
    apply_pert = any(r.perturbation is not None for r in records)

    workers = int(n_jobs) if n_jobs is not None else int(bundle.config.runtime.n_jobs)
    tag = "Robustez" if apply_pert else "Validação"

    X = extract_features_streaming(
        records,
        preprocessor=bundle.preprocessor,
        feat_cfg=bundle.config.features,
        apply_perturbation=apply_pert,
        n_jobs=workers,
        desc=f"Inferência {tag} [{bundle.config.experiment_name}]",
    )

    pred_labels, confidences, _ = bundle.model.predict_with_confidence(X)
    image_ids = [r.image_id for r in records]

    out_path = export_predictions_csv(
        image_ids=image_ids,
        predicted_labels=[str(lbl) for lbl in pred_labels],
        confidences=[float(c) for c in confidences],
        output_path=output_csv,
        allowed_classes=bundle.class_names,
        expected_ids=image_ids,
    )
    elapsed = time.perf_counter() - t0
    limit = int(bundle.config.runtime.max_inference_seconds)
    within_limit = elapsed <= limit
    if not within_limit:
        print(
            f"[!] AVISO: Inferência levou {elapsed:.2f}s (acima do limite de {limit}s)!",
            file=sys.stderr,
        )

    return {
        "experiment_name": bundle.config.experiment_name,
        "manifest": str(manifest_csv),
        "output_csv": str(out_path),
        "samples": len(records),
        "apply_perturbation": apply_pert,
        "elapsed_seconds": round(elapsed, 4),
        "within_time_limit": within_limit,
    }


# ---------------------------------------------------------------------------
# Subcomandos da CLI
# ---------------------------------------------------------------------------

def cmd_describe(args: argparse.Namespace) -> None:
    """Imprime especificações técnicas e ambiente do sistema PathoShift-CRC em JSON."""
    info = {
        "sistema": "PathoShift-CRC Pipeline (Entrega Única 2026/2)",
        "dataset_alvo": "PathoShift-CRC (subconjunto NCT-CRC-HE-100K-NONORM: 9 classes, 224x224 TIFF, 9.000 treino / 2.250 validação / 2.250 robustez)",
        "classes": list(OFFICIAL_CLASSES),
        "classificador_fixo": "StandardScaler + SVM RBF (C=1.0, gamma='scale', class_weight='balanced', probability=True, seed=42)",
        "proposta_pdi": "Filtro Bilateral leve (d=5, sigmaColor=35, sigmaSpace=35) + Normalização Reinhard tissue-aware (mediana em CIELAB, proteção de fundo por pixels, clamping [0.5, 2.0])",
        "guardrails": [
            "Dataset oficial estritamente somente leitura",
            "Treino exclusivo em manifests/train.csv",
            "Inferência 100% cega (pure-pixel, coluna label descartada, sem metadados na decisão)",
            "Congelamento criptográfico (outputs/freeze_record.json) antes de avaliar robustness.csv",
        ],
        "ambiente": get_environment_info(),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


def cmd_verify(args: argparse.Namespace) -> None:
    """Auditoria somente leitura do pacote oficial PathoShift-CRC."""
    stats = validate_official_package(
        args.dataset_dir,
        expected_size=224,
        check_all_images=not args.quick,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if (
        stats["overlap_train_validation"] > 0
        or stats["overlap_train_robustness_source"] > 0
        or stats["robustness_source_outside_validation"] > 0
        or stats["corrupted_count"] > 0
        or not stats["expected_size_ok"]
    ):
        print("[!] Falha na auditoria de integridade do pacote!", file=sys.stderr)
        sys.exit(1)
    print("[+] Pacote PathoShift-CRC íntegro e validado (somente leitura).")


def cmd_train(args: argparse.Namespace) -> None:
    """Treina um experimento exclusivamente em manifests/train.csv."""
    cfg = ExperimentConfig.load(args.config)
    _, bundle_path, meta = run_training(
        cfg,
        dataset_dir_override=args.dataset_dir,
        output_bundle_path=args.output_bundle,
    )
    print(f"[+] Treino concluído: {cfg.experiment_name}")
    print(f"[+] Bundle salvo em:  {bundle_path} ({meta['bundle_size_mib']:.2f} MiB)")
    print(f"[+] Tempo total:      {meta['train_timing']['total_formatado']}")


def cmd_infer(args: argparse.Namespace) -> None:
    """Executa inferência 100% cega em CPU-only e exporta CSV no contrato oficial."""
    robustness_flag = True if args.robustness else None
    summary = run_blind_inference(
        bundle_or_path=args.bundle,
        manifest_csv=args.manifest,
        dataset_dir=args.dataset_dir,
        output_csv=args.output,
        robustness=robustness_flag,
        n_jobs=args.n_jobs,
    )
    print(
        f"[+] Inferência concluída ({summary['samples']} imagens em {summary['elapsed_seconds']:.2f}s) -> {summary['output_csv']}"
    )


def _evaluate_predictions_against_manifest(
    dataset_dir: Path,
    manifest_csv: Path,
    predictions_csv: Path,
    output_json: Path,
) -> Dict[str, Any]:
    """Usa o avaliador oficial Node.js se disponível; caso contrário usa compute_metrics."""
    evaluator_mjs = dataset_dir / "evaluate_pathoshift_crc.mjs"
    if evaluator_mjs.exists() and shutil.which("node"):
        return run_official_evaluator(evaluator_mjs, manifest_csv, predictions_csv, output_json)

    gt = load_evaluation_ground_truth(manifest_csv)
    preds = load_predictions_csv(predictions_csv)
    y_true = [gt[r["image_id"]]["label"] for r in preds]
    y_pred = [r["predicted_label"] for r in preds]
    metrics = compute_metrics(y_true, y_pred, class_names=OFFICIAL_CLASSES)
    save_metrics(metrics, output_json)
    return metrics


def cmd_compare_val(args: argparse.Namespace) -> None:
    """
    Executa a matriz de ablação EXCLUSIVAMENTE em `train.csv` -> `validation.csv`
    (PROIBIDO ler `robustness.csv`) e grava `outputs/freeze_record.json` com hashes SHA-256.
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir = output_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    experiments_record: Dict[str, Any] = {}
    dataset_dir_ref: Optional[Path] = None

    print("\n" + "=" * 72)
    print("COMPARAÇÃO CONTROLADA EM VALIDAÇÃO (ZERO ACESSO A robustness.csv)")
    print("=" * 72)

    for cfg_path_str in args.configs:
        cfg_path = Path(cfg_path_str)
        cfg = ExperimentConfig.load(cfg_path)
        ds_dir = resolve_dataset_dir(args.dataset_dir or cfg.data.dataset_dir)
        dataset_dir_ref = ds_dir

        bundle_path = Path(cfg.models_dir) / f"{cfg.experiment_name}.joblib"
        if args.reuse_trained and bundle_path.exists():
            print(f"[*] Reutilizando bundle existente: {bundle_path}")
            bundle = PathoShiftBundle.load(bundle_path)
            train_meta = {
                "bundle_path": str(bundle_path),
                "bundle_size_mib": round(bundle_path.stat().st_size / (1024 * 1024), 4),
                "train_timing": bundle.train_timing,
            }
        else:
            bundle, bundle_path, train_meta = run_training(
                cfg,
                dataset_dir_override=str(ds_dir),
                output_bundle_path=str(bundle_path),
            )

        val_csv = ds_dir / cfg.data.validation_csv
        val_pred_csv = ablation_dir / f"predictions_validation_{cfg.experiment_name}.csv"
        val_infer = run_blind_inference(
            bundle_or_path=bundle,
            manifest_csv=val_csv,
            dataset_dir=ds_dir,
            output_csv=val_pred_csv,
            robustness=False,
        )

        val_metrics_json = ablation_dir / f"metrics_validation_{cfg.experiment_name}.json"
        val_metrics = _evaluate_predictions_against_manifest(
            ds_dir, val_csv, val_pred_csv, val_metrics_json
        )

        experiments_record[cfg.experiment_name] = {
            "experiment_name": cfg.experiment_name,
            "config_path": str(cfg_path),
            "config_sha256": sha256_file(cfg_path),
            "bundle_path": str(bundle_path),
            "bundle_sha256": sha256_file(bundle_path),
            "bundle_size_mib": train_meta["bundle_size_mib"],
            "train_timing": train_meta["train_timing"],
            "val_predictions_csv": str(val_pred_csv),
            "val_infer_seconds": val_infer["elapsed_seconds"],
            "validation_metrics": {
                "samples": val_metrics.get("samples"),
                "accuracy": val_metrics["accuracy"],
                "f1_macro": val_metrics["f1_macro"],
            },
        }
        print(
            f"  -> {cfg.experiment_name:28s} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1-macro: {val_metrics['f1_macro']:.4f} | Infer: {val_infer['elapsed_seconds']:.1f}s"
        )

    if args.baseline not in experiments_record:
        raise ValueError(f"Baseline '{args.baseline}' não está entre os experimentos executados.")
    if args.proposal not in experiments_record:
        raise ValueError(f"Proposta '{args.proposal}' não está entre os experimentos executados.")

    freeze_record = {
        "frozen_at": datetime.now().isoformat(),
        "git_commit": get_git_commit(Path.cwd()),
        "dataset_dir": str(dataset_dir_ref) if dataset_dir_ref else "",
        "baseline_experiment": args.baseline,
        "proposal_experiment": args.proposal,
        "note": "Registro criptográfico gerado ANTES de qualquer leitura de manifests/robustness.csv.",
        "environment": get_environment_info(),
        "experiments": experiments_record,
    }

    freeze_path = Path(args.freeze_output)
    save_metrics(freeze_record, freeze_path)
    print(f"\n[+] Registro de congelamento salvo em: {freeze_path}")
    print("[+] Próximo passo: executar `evaluate-final --frozen outputs/freeze_record.json` sem alterar nenhum parâmetro.")


def _plot_ablation_charts(
    ablation_rows: List[Dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Gera gráficos comparativos de Validação vs. Robustez e quebra pelas 4 perturbações."""
    names = [r["short_label"] for r in ablation_rows]
    val_f1s = [r["validation_f1_macro"] for r in ablation_rows]
    rob_f1s = [r["robustness_f1_macro"] for r in ablation_rows]
    deltas = [r["delta_f1_macro"] for r in ablation_rows]

    x = np.arange(len(names))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    b1 = ax1.bar(x - width / 2, val_f1s, width, label="Validação (limpa)", color="#2b6cb0")
    b2 = ax1.bar(x + width / 2, rob_f1s, width, label="Robustez (perturbada)", color="#dd6b20")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("F1-macro")
    ax1.set_title("F1-macro: Validação vs. Robustez (Ablação)", weight="bold")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

    colors_delta = ["#718096" if i == 0 else "#2f855a" if d < deltas[0] else "#c53030" for i, d in enumerate(deltas)]
    b3 = ax2.bar(x, deltas, width=0.55, color=colors_delta)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("ΔF1-macro (Val − Rob) [menor é melhor]")
    ax2.set_title("Queda de Desempenho sob Perturbação (ΔF1-macro)", weight="bold")
    ax2.grid(axis="y", alpha=0.3)
    for bar in b3:
        h = bar.get_height()
        ax2.annotate(f"{h:+.3f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8.5, xytext=(0, 2), textcoords="offset points")

    plt.tight_layout()
    fig.savefig(figures_dir / "ablation_val_vs_robustness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gráfico por tipo de perturbação
    pert_order = ["brightness_contrast", "gaussian_blur", "gaussian_noise", "jpeg"]
    pert_labels = ["Brilho/Contraste", "Desfoque Gaussiano", "Ruído Gaussiano", "Compressão JPEG"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    n_exp = len(ablation_rows)
    w = 0.8 / max(1, n_exp)
    px = np.arange(len(pert_order))
    palette = ["#4a5568", "#e53e3e", "#3182ce", "#805ad5", "#2f855a", "#d69e2e", "#319795"]

    for idx, row in enumerate(ablation_rows):
        vals = [row["by_perturbation"].get(p, {}).get("f1_macro", 0.0) for p in pert_order]
        offset = (idx - (n_exp - 1) / 2.0) * w
        bars = ax.bar(px + offset, vals, w, label=row["short_label"], color=palette[idx % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(px)
    ax.set_xticklabels(pert_labels, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1-macro")
    ax.set_title("Desempenho (F1-macro) por Tipo de Perturbação", weight="bold")
    ax.legend(ncol=min(n_exp, 3), fontsize=8.5, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(figures_dir / "robustness_by_perturbation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def verify_freeze_record(freeze_record: Dict[str, Any]) -> None:
    """
    Confere os hashes SHA-256 de TODOS os YAMLs e bundles registrados antes da leitura de robustness.csv.
    Recusa prosseguir se qualquer arquivo tiver sido modificado após o congelamento.
    """
    for exp_name, exp in freeze_record["experiments"].items():
        cfg_path = Path(exp["config_path"])
        bundle_path = Path(exp["bundle_path"])
        if not cfg_path.exists():
            raise RuntimeError(f"FREEZE VIOLATION: Config ausente para '{exp_name}': {cfg_path}")
        if not bundle_path.exists():
            raise RuntimeError(f"FREEZE VIOLATION: Bundle ausente para '{exp_name}': {bundle_path}")

        if sha256_file(cfg_path) != exp["config_sha256"]:
            raise RuntimeError(
                f"FREEZE VIOLATION: YAML de '{exp_name}' ({cfg_path}) foi modificado após o congelamento!"
            )
        if sha256_file(bundle_path) != exp["bundle_sha256"]:
            raise RuntimeError(
                f"FREEZE VIOLATION: Bundle de '{exp_name}' ({bundle_path}) foi modificado após o congelamento!"
            )


def cmd_evaluate_final(args: argparse.Namespace) -> None:
    """
    Avaliação final pós-congelamento sobre `validation.csv` e `robustness.csv`.
    - Verifica integridade criptográfica de `freeze_record.json`.
    - Roda todos os bundles congelados em `robustness.csv` para a tabela de ablação.
    - Exporta `outputs/predictions_validation.csv` e `outputs/predictions_robustness.csv` da proposta.
    - Invoca o avaliador oficial `evaluate_pathoshift_crc.mjs`.
    - Gera figuras oficiais (matrizes de confusão, ablação, perturbações, acertos/falhas, comparação visual).
    """
    freeze_path = Path(args.frozen)
    with open(freeze_path, "r", encoding="utf-8") as f:
        freeze_record = json.load(f)

    verify_freeze_record(freeze_record)
    print("[+] Integridade do congelamento verificada (todos os hashes SHA-256 conferem).")

    ds_dir = resolve_dataset_dir(args.dataset_dir or freeze_record["dataset_dir"])
    output_dir = Path(args.output_dir)
    ablation_dir = output_dir / "ablation"
    figures_dir = output_dir / "figures"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    val_csv = ds_dir / "manifests" / "validation.csv"
    rob_csv = ds_dir / "manifests" / "robustness.csv"
    val_gt = load_evaluation_ground_truth(val_csv)
    rob_gt = load_evaluation_ground_truth(rob_csv)

    baseline_name = freeze_record["baseline_experiment"]
    proposal_name = freeze_record["proposal_experiment"]

    short_labels = {
        "e0_baseline_raw": "E0: Raw",
        "e1_etapa1_reinhard_naive": "E1: Reinh. Ing.",
        "e2_ablation_reinhard_tissue": "E2: Reinh. Tiss.",
        "e3_ablation_bilateral": "E3: Bilateral",
        "e4_proposal_full": "E4: Bilat+Reinh*",
        "e4q_proposal_quality": "E4q: E4+Qual.",
        "e5_ablation_clahe_lab": "E5: Bilat+CLAHE",
    }

    ablation_results: Dict[str, Any] = {}
    ablation_rows_for_plot: List[Dict[str, Any]] = []
    rob_preds_by_exp: Dict[str, List[Dict[str, Any]]] = {}
    val_preds_by_exp: Dict[str, List[Dict[str, Any]]] = {}

    for exp_name, exp_info in freeze_record["experiments"].items():
        bundle = PathoShiftBundle.load(exp_info["bundle_path"])

        val_pred_csv = Path(exp_info["val_predictions_csv"])
        if not val_pred_csv.exists():
            run_blind_inference(bundle, val_csv, ds_dir, val_pred_csv, robustness=False)

        rob_pred_csv = ablation_dir / f"predictions_robustness_{exp_name}.csv"
        rob_infer = run_blind_inference(bundle, rob_csv, ds_dir, rob_pred_csv, robustness=True)

        val_metrics_json = ablation_dir / f"official_val_{exp_name}.json"
        rob_metrics_json = ablation_dir / f"official_rob_{exp_name}.json"
        val_metrics = _evaluate_predictions_against_manifest(ds_dir, val_csv, val_pred_csv, val_metrics_json)
        rob_metrics = _evaluate_predictions_against_manifest(ds_dir, rob_csv, rob_pred_csv, rob_metrics_json)

        val_rows = load_predictions_csv(val_pred_csv)
        rob_rows = load_predictions_csv(rob_pred_csv)
        val_preds_by_exp[exp_name] = val_rows
        rob_preds_by_exp[exp_name] = rob_rows

        rob_pred_map = {r["image_id"]: r["predicted_label"] for r in rob_rows}
        rob_summary = compute_robustness_summary(
            val_metrics, rob_metrics, rob_gt, rob_pred_map, class_names=OFFICIAL_CLASSES
        )

        ablation_results[exp_name] = {
            "experiment_name": exp_name,
            "bundle_size_mib": exp_info["bundle_size_mib"],
            "val_infer_seconds": exp_info["val_infer_seconds"],
            "rob_infer_seconds": rob_infer["elapsed_seconds"],
            "validation_official": val_metrics,
            "robustness_official": rob_metrics,
            "robustness_summary": rob_summary,
        }
        ablation_rows_for_plot.append({
            "experiment_name": exp_name,
            "short_label": short_labels.get(exp_name, exp_name),
            "validation_f1_macro": rob_summary["validation_f1_macro"],
            "robustness_f1_macro": rob_summary["robustness_f1_macro"],
            "delta_f1_macro": rob_summary["delta_f1_macro"],
            "by_perturbation": rob_summary["by_perturbation"],
        })

        print(
            f"  -> {exp_name:28s} | Val F1: {rob_summary['validation_f1_macro']:.4f} | "
            f"Rob F1: {rob_summary['robustness_f1_macro']:.4f} | ΔF1: {rob_summary['delta_f1_macro']:+.4f} | "
            f"Rob Infer: {rob_infer['elapsed_seconds']:.1f}s"
        )

    # Exporta CSVs oficiais da entrega (a partir da proposta congelada) e executa avaliador oficial
    official_val_csv = output_dir / "predictions_validation.csv"
    official_rob_csv = output_dir / "predictions_robustness.csv"
    shutil.copy2(freeze_record["experiments"][proposal_name]["val_predictions_csv"], official_val_csv)
    shutil.copy2(ablation_dir / f"predictions_robustness_{proposal_name}.csv", official_rob_csv)

    official_val_metrics = _evaluate_predictions_against_manifest(
        ds_dir, val_csv, official_val_csv, output_dir / "official_metrics_validation.json"
    )
    official_rob_metrics = _evaluate_predictions_against_manifest(
        ds_dir, rob_csv, official_rob_csv, output_dir / "official_metrics_robustness.json"
    )

    # Gráficos comparativos de ablação e perturbações
    _plot_ablation_charts(ablation_rows_for_plot, figures_dir)

    # Matrizes de confusão (Proposta E4 e Baseline E0)
    for label_tag, exp_key in [("proposal", proposal_name), ("baseline", baseline_name)]:
        vr = val_preds_by_exp[exp_key]
        plot_confusion_matrix(
            [val_gt[r["image_id"]]["label"] for r in vr],
            [r["predicted_label"] for r in vr],
            OFFICIAL_CLASSES,
            save_path=figures_dir / f"cm_validation_{label_tag}.png",
            title=f"Matriz de Confusão — Validação ({short_labels.get(exp_key, exp_key)})",
        )
        rr = rob_preds_by_exp[exp_key]
        plot_confusion_matrix(
            [rob_gt[r["image_id"]]["label"] for r in rr],
            [r["predicted_label"] for r in rr],
            OFFICIAL_CLASSES,
            save_path=figures_dir / f"cm_robustness_{label_tag}.png",
            title=f"Matriz de Confusão — Robustez ({short_labels.get(exp_key, exp_key)})",
        )

    # Análise qualitativa: acertos, falhas e casos recuperados em robustez
    prop_rob = rob_preds_by_exp[proposal_name]
    base_rob_map = {r["image_id"]: r["predicted_label"] for r in rob_preds_by_exp[baseline_name]}

    rob_records_by_id = {
        rec.image_id: rec for rec in load_inference_manifest(rob_csv, ds_dir, robustness=True)
    }

    ids_rob = [r["image_id"] for r in prop_rob]
    y_true_rob = [rob_gt[i]["label"] for i in ids_rob]
    y_pred_prop = [r["predicted_label"] for r in prop_rob]
    confs_prop = [r["confidence"] for r in prop_rob]
    y_pred_base = [base_rob_map[i] for i in ids_rob]

    err_stats_rob = find_errors(y_true_rob, y_pred_prop, confidences=confs_prop)
    cases = find_success_and_error_cases(
        ids_rob, y_true_rob, y_pred_prop, confs_prop, baseline_pred=y_pred_base, max_per_group=8
    )

    # Galeria combinada de ACERTOS e FALHAS (Robustez — Proposta)
    ok_imgs, ok_meta = [], []
    for item in cases["successes"][:4]:
        rec = rob_records_by_id[item["image_id"]]
        ok_imgs.append(load_pixel_array_for_record(rec, apply_perturbation=True))
        m = dict(item)
        m["perturbation"] = rob_gt[item["image_id"]]["perturbation"]
        ok_meta.append(m)

    err_imgs, err_meta = [], []
    for item in cases["errors"][:4]:
        rec = rob_records_by_id[item["image_id"]]
        err_imgs.append(load_pixel_array_for_record(rec, apply_perturbation=True))
        m = dict(item)
        m["perturbation"] = rob_gt[item["image_id"]]["perturbation"]
        err_meta.append(m)

    plot_success_and_error_gallery(
        ok_imgs,
        ok_meta,
        err_imgs,
        err_meta,
        save_path=figures_dir / "gallery_success_and_errors_robustness.png",
        title=f"Robustez ({short_labels.get(proposal_name, proposal_name)}): Acertos (topo) e Falhas (base)",
    )

    # Comparação visual (Original -> Perturbada -> Pré-processada E4), 1 caso por perturbação
    prop_bundle = PathoShiftBundle.load(freeze_record["experiments"][proposal_name]["bundle_path"])
    visual_rows = []
    for pert_name in ["brightness_contrast", "gaussian_blur", "gaussian_noise", "jpeg"]:
        # Prioriza um caso recuperado (Baseline errou e Proposta acertou) para essa perturbação
        chosen_idx = None
        for idx, img_id in enumerate(ids_rob):
            if rob_gt[img_id]["perturbation"] == pert_name and y_pred_base[idx] != y_true_rob[idx] and y_pred_prop[idx] == y_true_rob[idx]:
                chosen_idx = idx
                break
        if chosen_idx is None:
            for idx, img_id in enumerate(ids_rob):
                if rob_gt[img_id]["perturbation"] == pert_name:
                    chosen_idx = idx
                    break
        if chosen_idx is not None:
            img_id = ids_rob[chosen_idx]
            rec = rob_records_by_id[img_id]
            clean_img = read_image_rgb(rec.abs_path)
            pert_img = load_pixel_array_for_record(rec, apply_perturbation=True)
            prep_img = prop_bundle.preprocessor.transform(pert_img)
            visual_rows.append({
                "clean": clean_img,
                "perturbed": pert_img,
                "preprocessed": prep_img,
                "perturbation": pert_name,
                "y_true": y_true_rob[chosen_idx],
                "pred_baseline": y_pred_base[chosen_idx],
                "pred_proposal": y_pred_prop[chosen_idx],
            })

    plot_robustness_visual_comparison(
        visual_rows,
        save_path=figures_dir / "robustness_visual_comparison.png",
    )

    final_summary = {
        "evaluated_at": datetime.now().isoformat(),
        "freeze_record_path": str(freeze_path),
        "baseline_experiment": baseline_name,
        "proposal_experiment": proposal_name,
        "official_validation_metrics": official_val_metrics,
        "official_robustness_metrics": official_rob_metrics,
        "proposal_error_analysis_robustness": err_stats_rob,
        "qualitative_cases": {
            "recovered_count": int(sum(1 for i in range(len(ids_rob)) if y_pred_base[i] != y_true_rob[i] and y_pred_prop[i] == y_true_rob[i])),
            "regressed_count": int(sum(1 for i in range(len(ids_rob)) if y_pred_base[i] == y_true_rob[i] and y_pred_prop[i] != y_true_rob[i])),
            "samples": cases,
        },
        "ablation": ablation_results,
    }
    save_metrics(final_summary, output_dir / "final_evaluation_summary.json")

    print("\n" + "=" * 72)
    print(f"AVALIAÇÃO FINAL CONCLUÍDA — PROPOSTA: {proposal_name}")
    print(f"  Validação oficial : Acc={official_val_metrics['accuracy']:.4f} | F1-macro={official_val_metrics['f1_macro']:.4f}")
    print(f"  Robustez oficial  : Acc={official_rob_metrics['accuracy']:.4f} | F1-macro={official_rob_metrics['f1_macro']:.4f}")
    prop_delta = ablation_results[proposal_name]["robustness_summary"]["delta_f1_macro"]
    base_delta = ablation_results[baseline_name]["robustness_summary"]["delta_f1_macro"]
    print(f"  ΔF1-macro         : Proposta={prop_delta:+.4f} vs. Baseline={base_delta:+.4f}")
    print("=" * 72)


def cmd_validate_official(args: argparse.Namespace) -> None:
    """Invoca diretamente o avaliador oficial evaluate_pathoshift_crc.mjs via Node.js."""
    res = run_official_evaluator(
        args.evaluator, args.manifest, args.predictions, args.output
    )
    print(json.dumps({
        "samples": res.get("samples"),
        "accuracy": res.get("accuracy"),
        "f1_macro": res.get("f1_macro"),
        "output": args.output,
    }, indent=2, ensure_ascii=False))


def main() -> None:
    for _stream in (sys.stdout, sys.stderr):
        _reconf = getattr(_stream, "reconfigure", None)
        if callable(_reconf):
            try:
                _reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        prog="pathoshift",
        description="PathoShift-CRC (2026/2): Pipeline de Triagem Robusta em Patologia Digital",
    )
    subparsers = parser.add_subparsers(dest="command", help="Comando a ser executado")

    # describe
    subparsers.add_parser("describe", help="Exibe arquitetura, guardrails e hardware real")

    # verify
    p_ver = subparsers.add_parser("verify", help="Auditoria somente leitura do pacote oficial")
    p_ver.add_argument("--dataset-dir", default="./data/pathoshift-crc", help="Pasta do pacote PathoShift-CRC")
    p_ver.add_argument("--quick", action="store_true", help="Valida apenas manifestos (sem abrir todos os 11.250 TIFFs)")

    # train
    p_train = subparsers.add_parser("train", help="Treina um experimento exclusivamente em manifests/train.csv")
    p_train.add_argument("--config", required=True, help="Arquivo YAML de configuração")
    p_train.add_argument("--dataset-dir", default=None, help="Sobrescreve data.dataset_dir do YAML")
    p_train.add_argument("--output-bundle", default=None, help="Caminho de saída do .joblib")

    # infer
    p_inf = subparsers.add_parser("infer", help="Inferência 100%% cega (CPU-only) gerando CSV oficial")
    p_inf.add_argument("--bundle", required=True, help="Arquivo PathoShiftBundle (.joblib)")
    p_inf.add_argument("--manifest", required=True, help="CSV de entrada (validation.csv ou robustness.csv)")
    p_inf.add_argument("--dataset-dir", default="./data/pathoshift-crc", help="Pasta raiz das imagens")
    p_inf.add_argument("--output", required=True, help="Arquivo predictions_*.csv de saída")
    p_inf.add_argument("--robustness", action="store_true", help="Força modo perturbação determinística")
    p_inf.add_argument("--n-jobs", type=int, default=None, help="Número de workers CPU")

    # compare-val
    p_cmp = subparsers.add_parser("compare-val", help="Executa ablação apenas em validation.csv e gera freeze_record.json")
    p_cmp.add_argument("--configs", nargs="+", required=True, help="Lista de YAMLs da matriz de experimentos")
    p_cmp.add_argument("--baseline", default="e0_baseline_raw", help="Nome do experimento baseline")
    p_cmp.add_argument("--proposal", default="e4_proposal_full", help="Nome do experimento proposta congelada")
    p_cmp.add_argument("--dataset-dir", default=None, help="Pasta do pacote PathoShift-CRC")
    p_cmp.add_argument("--output-dir", default="./outputs", help="Diretório de saída")
    p_cmp.add_argument("--freeze-output", default="./outputs/freeze_record.json", help="Arquivo JSON de congelamento")
    p_cmp.add_argument("--reuse-trained", action="store_true", help="Reutiliza bundles já treinados se existirem")

    # evaluate-final
    p_fin = subparsers.add_parser("evaluate-final", help="Avaliação final pós-congelamento em robustness.csv")
    p_fin.add_argument("--frozen", default="./outputs/freeze_record.json", help="Arquivo freeze_record.json")
    p_fin.add_argument("--dataset-dir", default=None, help="Pasta do pacote PathoShift-CRC")
    p_fin.add_argument("--output-dir", default="./outputs", help="Diretório de saída")

    # validate-official
    p_val = subparsers.add_parser("validate-official", help="Executa o avaliador oficial evaluate_pathoshift_crc.mjs")
    p_val.add_argument("--evaluator", default="./data/pathoshift-crc/evaluate_pathoshift_crc.mjs")
    p_val.add_argument("--manifest", required=True)
    p_val.add_argument("--predictions", required=True)
    p_val.add_argument("--output", required=True)

    args = parser.parse_args()
    dispatch = {
        "describe": cmd_describe,
        "verify": cmd_verify,
        "train": cmd_train,
        "infer": cmd_infer,
        "compare-val": cmd_compare_val,
        "evaluate-final": cmd_evaluate_final,
        "validate-official": cmd_validate_official,
    }
    if args.command in dispatch:
        dispatch[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
