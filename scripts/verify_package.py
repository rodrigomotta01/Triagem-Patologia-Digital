"""
verify_package.py — Auditoria somente leitura do pacote oficial PathoShift-CRC.
Substitui o antigo `download_dataset.py` (Kather 2016), que não é permitido nesta entrega.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pathoshift.data.loader import validate_official_package


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifica integridade (somente leitura) do pacote PathoShift-CRC.")
    parser.add_argument("--dataset-dir", default="./data/pathoshift-crc")
    parser.add_argument("--quick", action="store_true", help="Valida manifestos sem abrir todos os TIFFs")
    args = parser.parse_args()

    stats = validate_official_package(args.dataset_dir, expected_size=224, check_all_images=not args.quick)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if (
        stats["overlap_train_validation"] > 0
        or stats["overlap_train_robustness_source"] > 0
        or stats["robustness_source_outside_validation"] > 0
        or stats["corrupted_count"] > 0
        or not stats["expected_size_ok"]
    ):
        print("[!] Erro de integridade detectado no pacote.", file=sys.stderr)
        sys.exit(1)
    print("[+] Pacote oficial PathoShift-CRC íntegro (somente leitura).")


if __name__ == "__main__":
    main()
