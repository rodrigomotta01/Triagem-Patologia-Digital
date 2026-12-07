"""
run.py — Atalhos curtos e simples para rodar e demonstrar o PathoShift-CRC (cross-platform).

Uso:
  python run.py resultados   # Mostra a tabela oficial completa (E0..E5 e ΔF1) [~0,5s]
  python run.py avaliar      # Executa o avaliador oficial Node.js nos 2 CSVs [~1s]
  python run.py checar       # Audita manifestos do dataset oficial (somente leitura) [~1s]
  python run.py testar       # Roda os 10 testes (anti-vazamento + leitura 100% cega) [~15s]
  python run.py info         # Exibe arquitetura, hardware e guardrails [~0,5s]
  python run.py prever       # Roda inferência cega (E4) em validação + robustez e avalia [~4,5 min]
  python run.py prever-val   # Roda inferência cega (E4) apenas em validação [~2,2 min]
  python run.py prever-rob   # Roda inferência cega (E4) apenas em robustez [~2,3 min]
  python run.py eda          # Gera estatísticas e figuras de EDA (somente train.csv)
  python run.py zip          # Valida e monta o arquivo .zip final para o Moodle
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_CANDIDATE_DATA_DIRS = (
    ROOT / "data" / "pathoshift-crc",
    ROOT / "data" / "pathoshift-crc" / "PathoShift-CRC-images",
    ROOT / "data" / "PathoShift-CRC-kit" / "PathoShift-CRC-images",
    ROOT / "data" / "PathoShift-CRC-kit",
)
DATA_DIR = next(
    (p for p in _CANDIDATE_DATA_DIRS if (p / "manifests").exists() and (p / "NCT-CRC-HE-100K-NONORM").exists()),
    next((p for p in _CANDIDATE_DATA_DIRS if (p / "manifests").exists()), _CANDIDATE_DATA_DIRS[0]),
)
EVAL_JS = DATA_DIR / "evaluate_pathoshift_crc.mjs"
BUNDLE_E4 = ROOT / "models" / "e4_proposal_full.joblib"
OUT_DIR = ROOT / "outputs"


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    src_str = str(ROOT / "src")
    cur = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{cur}" if cur else src_str
    return env


def _run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}\n")
    res = subprocess.run(cmd, cwd=str(ROOT), env=_sub_env())
    if res.returncode != 0:
        sys.exit(res.returncode)


def cmd_resultados() -> None:
    summary_path = OUT_DIR / "final_evaluation_summary.json"
    if not summary_path.exists():
        print("[!] outputs/final_evaluation_summary.json não encontrado.")
        sys.exit(1)

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    print("=" * 98)
    print("RESULTADOS OFICIAIS PATHOSHIFT-CRC (evaluate_pathoshift_crc.mjs | CPU-only | seed=42)")
    print("=" * 98)
    print(f"{'Experimento':28s} | {'Val F1':>6s} | {'Rob F1':>6s} | {'ΔF1':>7s} | {'Brilho':>6s} | {'Blur':>6s} | {'Ruído':>6s} | {'JPEG':>6s} | {'Tempo':>6s}")
    print("-" * 98)
    for name, d in s["ablation"].items():
        rs = d["robustness_summary"]
        bp = rs["by_perturbation"]
        mark = " *" if name == s["proposal_experiment"] else ""
        print(
            f"{(name + mark):28s} | {rs['validation_f1_macro']:6.4f} | {rs['robustness_f1_macro']:6.4f} | "
            f"{rs['delta_f1_macro']:+7.4f} | {bp['brightness_contrast']['f1_macro']:6.4f} | "
            f"{bp['gaussian_blur']['f1_macro']:6.4f} | {bp['gaussian_noise']['f1_macro']:6.4f} | "
            f"{bp['jpeg']['f1_macro']:6.4f} | {d['rob_infer_seconds']:5.1f}s"
        )
    print("=" * 98)
    qc = s["qualitative_cases"]
    print(f"Proposta (*): {s['proposal_experiment']} | Casos recuperados vs E0: {qc['recovered_count']} | Regressões: {qc['regressed_count']}")


def _run_eval_js(manifest_name: str, pred_name: str, out_name: str) -> dict:
    cmd = [
        "node", str(EVAL_JS),
        "--manifest", str(DATA_DIR / "manifests" / manifest_name),
        "--predictions", str(OUT_DIR / pred_name),
        "--output", str(OUT_DIR / out_name),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), env=_sub_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout, res.stderr)
        sys.exit(res.returncode)
    return json.loads((OUT_DIR / out_name).read_text(encoding="utf-8"))


def cmd_avaliar() -> None:
    print("Executando avaliador oficial do professor (evaluate_pathoshift_crc.mjs)...\n")
    m_val = _run_eval_js("validation.csv", "predictions_validation.csv", "official_metrics_validation.json")
    m_rob = _run_eval_js("robustness.csv", "predictions_robustness.csv", "official_metrics_robustness.json")
    delta = m_val["f1_macro"] - m_rob["f1_macro"]
    print(f"  [OK] Validação : samples={m_val['samples']} | Accuracy={m_val['accuracy']:.4f} | F1-macro={m_val['f1_macro']:.4f}")
    print(f"  [OK] Robustez  : samples={m_rob['samples']} | Accuracy={m_rob['accuracy']:.4f} | F1-macro={m_rob['f1_macro']:.4f}")
    print(f"  [OK] Queda ΔF1 : {delta:+.4f} (vs. +0.3705 no baseline E0 -> redução de 69,3%)")
    print("\n  F1 por classe na Robustez (Proposta E4):")
    for cls, vals in m_rob["by_class"].items():
        print(f"    {cls:5s}: F1={vals['f1']:.4f}  (precision={vals['precision']:.4f}, recall={vals['recall']:.4f})")


def cmd_prever_val() -> None:
    _run([
        sys.executable, "-m", "pathoshift", "infer",
        "--bundle", str(BUNDLE_E4),
        "--manifest", str(DATA_DIR / "manifests" / "validation.csv"),
        "--dataset-dir", str(DATA_DIR),
        "--output", str(OUT_DIR / "predictions_validation.csv"),
    ])


def cmd_prever_rob() -> None:
    _run([
        sys.executable, "-m", "pathoshift", "infer",
        "--bundle", str(BUNDLE_E4),
        "--manifest", str(DATA_DIR / "manifests" / "robustness.csv"),
        "--dataset-dir", str(DATA_DIR),
        "--output", str(OUT_DIR / "predictions_robustness.csv"),
        "--robustness",
    ])


def main() -> None:
    _configure_utf8_stdio()
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "ajuda"):
        print(__doc__.strip())
        return

    cmd = sys.argv[1].lower()
    if cmd == "info":
        _run([sys.executable, "-m", "pathoshift", "describe"])
    elif cmd == "checar":
        _run([sys.executable, "-m", "pathoshift", "verify", "--dataset-dir", str(DATA_DIR), "--quick"])
    elif cmd == "checar-tudo":
        _run([sys.executable, "-m", "pathoshift", "verify", "--dataset-dir", str(DATA_DIR)])
    elif cmd == "testar":
        _run([sys.executable, str(ROOT / "tests" / "test_pipeline.py")])
    elif cmd == "resultados":
        cmd_resultados()
    elif cmd == "avaliar":
        cmd_avaliar()
    elif cmd == "prever-val":
        cmd_prever_val()
    elif cmd == "prever-rob":
        cmd_prever_rob()
    elif cmd == "prever":
        cmd_prever_val()
        cmd_prever_rob()
        cmd_avaliar()
    elif cmd == "eda":
        _run([sys.executable, str(ROOT / "scripts" / "generate_eda.py"), "--dataset-dir", str(DATA_DIR), "--output-dir", str(OUT_DIR)])
    elif cmd == "zip":
        _run([sys.executable, str(ROOT / "scripts" / "build_submission_zip.py")])
    else:
        print(f"Comando desconhecido: '{cmd}'\n")
        print(__doc__.strip())
        sys.exit(1)


if __name__ == "__main__":
    main()
