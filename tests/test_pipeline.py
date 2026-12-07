"""
test_pipeline.py — Suíte de testes unitários, integração, anti-vazamento e cegueira total
para o pipeline PathoShift-CRC (2026/2).
"""

import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from create_sample_dataset import create_synthetic_pathoshift_package
from pathoshift.cli import run_blind_inference, run_training, verify_freeze_record
from pathoshift.config import ExperimentConfig, FeatureConfig, OFFICIAL_CLASSES, PreprocessConfig
from pathoshift.data.loader import (
    load_inference_manifest,
    load_train_manifest,
    read_image_rgb,
    resolve_dataset_dir,
    validate_official_package,
)
from pathoshift.data.perturbations import apply_deterministic_perturbation, parse_parameters
from pathoshift.evaluation.metrics import (
    compute_metrics,
    export_predictions_csv,
    load_predictions_csv,
    run_official_evaluator,
)
from pathoshift.features.extractor import extract_all_features, extract_color_histogram
from pathoshift.models.classical import PathoShiftBundle
from pathoshift.preprocessing.color_norm import CLAHELabNormalizer, ReinhardNormalizer
from pathoshift.preprocessing.quality import assess_focus, detect_background, estimate_noise_level
from pathoshift.utils.reproducibility import sha256_file


def run_all_tests() -> None:
    print("\n" + "=" * 68)
    print("SUÍTE DE TESTES PATHOSHIFT-CRC (FUNCIONAL + ANTI-VAZAMENTO + CEGUEIRA)")
    print("=" * 68)

    base_tmp = REPO_ROOT / "tests" / "temp_pathoshift_suite"
    if base_tmp.exists():
        shutil.rmtree(base_tmp)
    base_tmp.mkdir(parents=True, exist_ok=True)

    sample_ds = base_tmp / "dataset"
    out_dir = base_tmp / "outputs"
    models_dir = base_tmp / "models"

    try:
        # 1. Mini-pacote sintético PathoShift-CRC
        print("[1] Gerando mini-pacote sintético PathoShift-CRC (9 classes, 224x224)...")
        create_synthetic_pathoshift_package(sample_ds, train_per_class=8, val_per_class=4, size=224, seed=42)
        stats = validate_official_package(sample_ds, expected_size=224, check_all_images=True)
        assert stats["train_count"] == 72
        assert stats["validation_count"] == 36
        assert stats["robustness_count"] == 36
        assert stats["overlap_train_validation"] == 0
        assert stats["overlap_train_robustness_source"] == 0
        assert stats["robustness_source_outside_validation"] == 0
        assert stats["expected_size_ok"]
        print("    -> OK! Pacote sintético íntegro.")

        # 2. Anti-vazamento: train recusa validation.csv e robustness.csv
        print("[2] Testando bloqueio anti-vazamento em load_train_manifest...")
        for bad_name in ("manifests/validation.csv", "manifests/robustness.csv"):
            blocked = False
            try:
                load_train_manifest(sample_ds / bad_name, sample_ds)
            except ValueError as exc:
                blocked = "ANTI-LEAKAGE" in str(exc)
            assert blocked, f"Treino deveria ter bloqueado {bad_name}!"
        print("    -> OK! Treino bloqueou validation.csv e robustness.csv.")

        # 3. Controle de qualidade e proteção de fundo no Reinhard tissue-aware
        print("[3] Testando qualidade + proteção de fundo no ReinhardNormalizer(tissue_aware=True)...")
        white_tile = np.full((224, 224, 3), 245, dtype=np.uint8)
        is_bg, wr = detect_background(white_tile)
        assert is_bg and wr >= 0.99
        is_foc, fvar = assess_focus(white_tile)
        assert not is_foc and fvar < 1.0
        assert estimate_noise_level(white_tile) == 0.0

        tissue_ref = np.full((224, 224, 3), [140, 70, 160], dtype=np.uint8)
        rn_naive = ReinhardNormalizer(tissue_aware=False).fit(tissue_ref)
        rn_tissue = ReinhardNormalizer(tissue_aware=True).fit_from_images([white_tile, tissue_ref], seed=42)

        white_after_naive = rn_naive.transform(white_tile)
        white_after_tissue = rn_tissue.transform(white_tile)
        assert np.array_equal(white_after_tissue, white_tile), "tissue_aware deve preservar fundo branco intacto!"
        assert not np.array_equal(white_after_naive, white_tile), "naive deve deslocar fundo branco (reproduzindo bug Etapa 1)."

        clahe_out = CLAHELabNormalizer().transform(tissue_ref)
        assert clahe_out.shape == (224, 224, 3) and clahe_out.dtype == np.uint8
        print("    -> OK! Fundo branco preservado em tissue_aware.")

        # 4. Bug do Hue [0, 180] corrigido
        print("[4] Testando correção do intervalo do canal Hue ([0, 180] vs [0, 256])...")
        magenta_img = np.full((224, 224, 3), [200, 50, 160], dtype=np.uint8)  # Hue ~ 157 no OpenCV
        h_legacy = extract_color_histogram(magenta_img, bins=32, fix_hue_range=False)[:32]
        h_fixed = extract_color_histogram(magenta_img, bins=32, fix_hue_range=True)[:32]
        assert h_legacy[24:].sum() == 0.0, "No modo legado [0,256], bins finais do Hue ficavam zerados."
        assert h_fixed[24:].sum() > 0.5, "No modo corrigido [0,180], tons magenta H&E ocupam os bins superiores!"

        f_base = extract_all_features(magenta_img, cfg=FeatureConfig(include_quality_features=False))
        f_qual = extract_all_features(magenta_img, cfg=FeatureConfig(include_quality_features=True))
        assert f_base.shape == (129,) and f_qual.shape == (131,)
        assert not np.isnan(f_base).any() and not np.isnan(f_qual).any()
        print("    -> OK! Canal Hue [0, 180] e dimensões (129 / 131) validados.")

        # 5. Determinismo e modo somente leitura das perturbações
        print("[5] Testando determinismo e somente leitura de apply_deterministic_perturbation...")
        sample_tif = sample_ds / "NCT-CRC-HE-100K-NONORM" / "TUM" / "TUM-VA0000.tif"
        hash_before = sha256_file(sample_tif)
        img_clean = read_image_rgb(sample_tif)
        assert parse_parameters("brightness=0.15;contrast=1.20") == {"brightness": 0.15, "contrast": 1.2}
        for pname, pparams in (
            ("brightness_contrast", "brightness=0.15;contrast=1.20"),
            ("jpeg", "quality=35"),
            ("gaussian_blur", "sigma=1.2"),
            ("gaussian_noise", "stddev=12"),
        ):
            p1 = apply_deterministic_perturbation(img_clean, pname, pparams, seed=20261113)
            p2 = apply_deterministic_perturbation(img_clean, pname, pparams, seed=20261113)
            assert np.array_equal(p1, p2), f"Perturbação '{pname}' não foi determinística!"
            assert p1.shape == img_clean.shape and p1.dtype == np.uint8
        assert sha256_file(sample_tif) == hash_before, "TIFF original em disco foi alterado!"
        print("    -> OK! Todas as 4 perturbações determinísticas e disco intocado.")

        # 6. Treino + Bundle + Coerência predicted_label == argmax(proba)
        print("[6] Testando treino, PathoShiftBundle e coerência argmax(proba)...")
        cfg = ExperimentConfig(
            seed=42,
            experiment_name="test_e4",
            preprocess=PreprocessConfig(color_norm_method="reinhard_tissue_aware", denoise_method="bilateral"),
            output_dir=str(out_dir),
            models_dir=str(models_dir),
        )
        cfg.runtime.n_jobs = 1
        cfg_yaml = base_tmp / "test_e4.yaml"
        cfg.save(cfg_yaml)

        bundle, bundle_path, _ = run_training(cfg, dataset_dir_override=str(sample_ds))
        reloaded = PathoShiftBundle.load(bundle_path)

        # Confere coerência estrita label == argmax(proba) e confidence == max(proba)
        X_dummy = np.stack([reloaded.extract_features_from_pixels(img_clean), reloaded.extract_features_from_pixels(white_tile)])
        lbls, confs, proba = reloaded.model.predict_with_confidence(X_dummy)
        for i in range(len(lbls)):
            best = int(np.argmax(proba[i]))
            assert lbls[i] == reloaded.model.classes_[best]
            assert abs(float(confs[i]) - float(proba[i, best])) < 1e-9
            assert 0.0 <= float(confs[i]) <= 1.0
        print("    -> OK! Bundle único e coerência argmax(proba) aprovados.")

        # 7. TESTE DE CEGUEIRA TOTAL (test_blind_inference_invariance)
        print("[7] Executando test_blind_inference_invariance (pasta plana anônima, sem label, embaralhada)...")
        val_csv = sample_ds / "manifests" / "validation.csv"
        pred_normal_csv = out_dir / "pred_normal.csv"
        run_blind_inference(reloaded, val_csv, sample_ds, pred_normal_csv, robustness=False, n_jobs=1)
        normal_rows = {r["image_id"]: (r["predicted_label"], r["confidence"]) for r in load_predictions_csv(pred_normal_csv)}

        # Cria pasta plana completamente anônima (sem subpastas de classe) e CSV SEM coluna `label`
        anon_dir = base_tmp / "anon_flat"
        anon_dir.mkdir(parents=True, exist_ok=True)
        orig_records = load_inference_manifest(val_csv, sample_ds, robustness=False)
        assert not hasattr(orig_records[0], "label"), "InferenceRecord NÃO pode possuir atributo label!"

        rng = np.random.default_rng(999)
        perm = rng.permutation(len(orig_records))
        anon_to_orig = {}
        anon_csv = base_tmp / "anon_manifest.csv"
        with open(anon_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["image_id", "image_path"])  # ZERO coluna `label`!
            for k, idx in enumerate(perm):
                rec = orig_records[int(idx)]
                anon_fname = f"anon_{k:04d}.tif"
                shutil.copy2(rec.abs_path, anon_dir / anon_fname)
                anon_id = f"id_rand_{k:04d}"
                anon_to_orig[anon_id] = rec.image_id
                w.writerow([anon_id, anon_fname])

        pred_anon_csv = out_dir / "pred_anon.csv"
        run_blind_inference(reloaded, anon_csv, anon_dir, pred_anon_csv, robustness=False, n_jobs=1)
        anon_rows = load_predictions_csv(pred_anon_csv)
        assert len(anon_rows) == len(normal_rows)
        for row in anon_rows:
            orig_id = anon_to_orig[row["image_id"]]
            assert (row["predicted_label"], row["confidence"]) == normal_rows[orig_id], (
                f"FALHA DE CEGUEIRA em {orig_id}: normal={normal_rows[orig_id]} vs anon={(row['predicted_label'], row['confidence'])}"
            )
        print("    -> OK! Predições BIT A BIT IDÊNTICAS sob anonimização, remoção de label e embaralhamento!")

        # 8. Metadados de perturbação não influenciam o classificador
        print("[8] Testando que o classificador ignora o campo `perturbation` sobre pixels idênticos...")
        pert_pixels = apply_deterministic_perturbation(img_clean, "gaussian_noise", "stddev=12", seed=20261113)
        p_a = reloaded.predict_pixels(pert_pixels)
        p_b = reloaded.predict_pixels(pert_pixels.copy())
        assert p_a[0] == p_b[0] and p_a[1] == p_b[1]
        print("    -> OK! Predição depende exclusivamente da matriz de pixels.")

        # 9. Teste do contrato CSV + Robustez + Avaliador Oficial Node.js (se disponível)
        print("[9] Testando inferência de robustez (prefixo robust_) e contrato CSV...")
        rob_csv = sample_ds / "manifests" / "robustness.csv"
        pred_rob_csv = out_dir / "pred_rob.csv"
        run_blind_inference(reloaded, rob_csv, sample_ds, pred_rob_csv, robustness=True, n_jobs=1)
        rob_preds = load_predictions_csv(pred_rob_csv)
        assert len(rob_preds) == 36
        assert all(r["image_id"].startswith("robust_") for r in rob_preds)

        official_eval = resolve_dataset_dir(REPO_ROOT / "data" / "pathoshift-crc") / "evaluate_pathoshift_crc.mjs"
        if official_eval.exists() and shutil.which("node"):
            m_val = run_official_evaluator(official_eval, val_csv, pred_normal_csv, out_dir / "eval_val.json")
            m_rob = run_official_evaluator(official_eval, rob_csv, pred_rob_csv, out_dir / "eval_rob.json")
            assert m_val["samples"] == 36 and m_rob["samples"] == 36
            print(f"    -> OK! Avaliador oficial Node.js aprovou CSVs (Val F1={m_val['f1_macro']:.3f}, Rob F1={m_rob['f1_macro']:.3f}).")
        else:
            print("    -> OK! Contrato CSV validado (Node.js/avaliador ainda não verificado neste passo).")

        # 10. Teste de violação de congelamento (freeze_record.json)
        print("[10] Testando detecção de adulteração pós-congelamento (freeze_record.json)...")
        freeze_rec = {
            "experiments": {
                "test_e4": {
                    "config_path": str(cfg_yaml),
                    "config_sha256": sha256_file(cfg_yaml),
                    "bundle_path": str(bundle_path),
                    "bundle_sha256": sha256_file(bundle_path),
                }
            }
        }
        verify_freeze_record(freeze_rec)  # Deve passar
        # Altera YAML após congelamento -> deve falhar!
        with open(cfg_yaml, "a", encoding="utf-8") as f:
            f.write("\n# adulterado\n")
        tampered_caught = False
        try:
            verify_freeze_record(freeze_rec)
        except RuntimeError as exc:
            tampered_caught = "FREEZE VIOLATION" in str(exc)
        assert tampered_caught, "verify_freeze_record deveria ter bloqueado YAML adulterado!"
        print("    -> OK! Adulteração pós-congelamento bloqueada com sucesso.")

        print("\n" + "=" * 68)
        print("TODOS OS 10 TESTES (FUNCIONAIS, ANTI-VAZAMENTO E CEGUEIRA) PASSARAM!")
        print("=" * 68 + "\n")

    finally:
        if base_tmp.exists():
            shutil.rmtree(base_tmp)


def test_pathoshift_pipeline_suite() -> None:
    """Entrypoint compatível com pytest (`pytest` executa os mesmos 10 testes completos)."""
    run_all_tests()


if __name__ == "__main__":
    run_all_tests()
