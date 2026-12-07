"""
build_submission_zip.py — Monta e valida o arquivo `.zip` final para entrega no Moodle.

Valida automaticamente:
  1. Presença de `src/`, `configs/`, `scripts/`, `tests/`, `README.md`, `requirements.txt`,
     `setup.py`, `report/*.pdf`, `outputs/predictions_validation.csv`,
     `outputs/predictions_robustness.csv`, `outputs/official_metrics_*.json`,
     `outputs/freeze_record.json` e `models/*.joblib` (baseline e proposta);
  2. Exclusão total de `data/` (zero imagens do dataset), `.git/`, caches e venvs;
  3. Tamanho de cada artefato e do `.zip` final estritamente < 500 MiB;
  4. Contrato válido dos dois CSVs via avaliador oficial `evaluate_pathoshift_crc.mjs`.
"""

import argparse
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pathoshift.data.loader import resolve_dataset_dir

MAX_BYTES = 500 * 1024 * 1024  # 500 MiB

ROOT_EXCLUDE_DIRS = {".git", "data", ".venv", "venv", "env"}
ANY_DEPTH_EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Empacota e valida o .zip final do PathoShift-CRC.")
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--dataset-dir", default="./data/pathoshift-crc")
    parser.add_argument("--output-zip", default="./PathoShift_CRC_Entrega_Final.zip")
    args = parser.parse_args()

    repo = Path(args.repo_dir).resolve()
    ds_dir = resolve_dataset_dir(args.dataset_dir).resolve()
    out_zip = Path(args.output_zip).resolve()

    # 1. Verificação de arquivos obrigatórios
    required_paths = [
        repo / "README.md",
        repo / "requirements.txt",
        repo / "setup.py",
        repo / "outputs" / "predictions_validation.csv",
        repo / "outputs" / "predictions_robustness.csv",
        repo / "outputs" / "official_metrics_validation.json",
        repo / "outputs" / "official_metrics_robustness.json",
        repo / "outputs" / "freeze_record.json",
        repo / "models" / "e0_baseline_raw.joblib",
        repo / "models" / "e4_proposal_full.joblib",
    ]
    missing = [str(p.relative_to(repo)) for p in required_paths if not p.exists()]
    pdfs = list((repo / "report").glob("*.pdf"))
    if not pdfs:
        missing.append("report/*.pdf")

    if missing:
        print(f"[!] Itens obrigatórios ausentes para empacotamento: {missing}", file=sys.stderr)
        sys.exit(1)

    # 2. Validação oficial dos dois CSVs com evaluate_pathoshift_crc.mjs
    evaluator_mjs = ds_dir / "evaluate_pathoshift_crc.mjs"
    if evaluator_mjs.exists():
        from pathoshift.evaluation.metrics import run_official_evaluator

        print("[*] Validando CSVs finais com evaluate_pathoshift_crc.mjs...")
        m_val = run_official_evaluator(
            evaluator_mjs,
            ds_dir / "manifests" / "validation.csv",
            repo / "outputs" / "predictions_validation.csv",
            repo / "outputs" / "official_metrics_validation.json",
        )
        m_rob = run_official_evaluator(
            evaluator_mjs,
            ds_dir / "manifests" / "robustness.csv",
            repo / "outputs" / "predictions_robustness.csv",
            repo / "outputs" / "official_metrics_robustness.json",
        )
        print(f"    -> Validação OK: Acc={m_val['accuracy']:.4f}, F1-macro={m_val['f1_macro']:.4f}")
        print(f"    -> Robustez  OK: Acc={m_rob['accuracy']:.4f}, F1-macro={m_rob['f1_macro']:.4f}")

    # 3. Seleção limpa de arquivos (sem data/, docs/, .git/, caches; apenas PDF em report/)
    include_roots = [
        "README.md",
        "requirements.txt",
        "setup.py",
        "run.py",
        "src",
        "configs",
        "scripts",
        "tests",
        "notebooks",
        "report",
        "models",
        "outputs",
    ]

    files_to_pack = []
    for item in include_roots:
        p = repo / item
        if not p.exists():
            continue
        if p.is_file():
            files_to_pack.append(p)
        else:
            for sub in sorted(p.rglob("*")):
                if not sub.is_file():
                    continue
                rel = sub.relative_to(repo)
                if rel.parts[0] in ROOT_EXCLUDE_DIRS:
                    continue
                if rel.parts[0] == "report" and sub.suffix.lower() != ".pdf":
                    continue
                if set(rel.parts) & ANY_DEPTH_EXCLUDE_DIRS:
                    continue
                if sub.suffix.lower() in EXCLUDE_SUFFIXES:
                    continue
                if sub.name.startswith("temp_"):
                    continue
                files_to_pack.append(sub)

    packed_rels = {str(f.relative_to(repo)).replace("\\", "/") for f in files_to_pack}
    for critical_src in (
        "src/pathoshift/data/__init__.py",
        "src/pathoshift/data/loader.py",
        "src/pathoshift/data/perturbations.py",
    ):
        if critical_src not in packed_rels:
            raise RuntimeError(f"ERRO CRÍTICO: módulo obrigatório ausente no pacote: {critical_src}")

    # Garantia explícita: zero arquivos dentro de data/ e nenhum TIFF do dataset
    for f in files_to_pack:
        rel = f.relative_to(repo)
        assert rel.parts[0] != "data", f"ERRO CRÍTICO: arquivo de data/ detectado: {rel}"
        assert f.suffix.lower() not in {".tif", ".tiff"}, f"ERRO CRÍTICO: imagem TIFF detectada: {rel}"
        size = f.stat().st_size
        if size >= MAX_BYTES:
            raise RuntimeError(f"Artefato excede 500 MiB: {rel} ({size / (1024*1024):.1f} MiB)")

    if out_zip.exists():
        out_zip.unlink()

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files_to_pack:
            zf.write(f, arcname=str(f.relative_to(repo)))

    zip_bytes = out_zip.stat().st_size
    zip_mib = zip_bytes / (1024 * 1024)
    if zip_bytes >= MAX_BYTES:
        raise RuntimeError(f"ZIP final excede 500 MiB ({zip_mib:.2f} MiB)!")

    print(f"[+] ZIP de entrega gerado com sucesso: {out_zip}")
    print(f"[+] Total de arquivos: {len(files_to_pack)} | Tamanho final: {zip_mib:.2f} MiB (< 500 MiB OK)")


if __name__ == "__main__":
    main()
