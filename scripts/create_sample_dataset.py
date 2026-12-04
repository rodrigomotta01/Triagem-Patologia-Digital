"""
create_sample_dataset.py — Gera um mini-pacote sintético no formato EXATO do PathoShift-CRC
(9 classes ADI..TUM, TIFF 224x224, manifests/{train,validation,robustness,labels}.csv)
para testes unitários e validação rápida sem depender dos 1,62 GB reais.
"""

import argparse
import csv
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
PERTURBATIONS = (
    ("brightness_contrast", "brightness=0.15;contrast=1.20"),
    ("jpeg", "quality=35"),
    ("gaussian_blur", "sigma=1.2"),
    ("gaussian_noise", "stddev=12"),
)


def _synth_tile(class_name: str, c_idx: int, rng: np.random.Generator, size: int = 224) -> np.ndarray:
    """Gera tile sintético 224x224 com assinatura visual distinta por classe."""
    if class_name == "BACK":
        return rng.integers(235, 255, size=(size, size, 3), dtype=np.uint8)

    if class_name == "ADI":
        # Vacúolos brancos com finas paredes rosadas
        arr = rng.integers(230, 250, size=(size, size, 3), dtype=np.uint8)
        arr[::28, :, :] = [210, 140, 180]
        arr[:, ::28, :] = [210, 140, 180]
        return arr

    # Demais tecidos H&E: combinações distintas de cor base + padrão espacial
    palettes = {
        "DEB": (185, 130, 165),
        "LYM": (110, 65, 165),
        "MUC": (205, 175, 215),
        "MUS": (195, 110, 150),
        "NORM": (165, 105, 175),
        "STR": (210, 135, 170),
        "TUM": (135, 75, 160),
    }
    base = np.array(palettes.get(class_name, (150, 100, 160)), dtype=np.int16)
    noise = rng.integers(-22, 23, size=(size, size, 3))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)

    # Adiciona textura direcional/celular distinta por classe
    step = 6 + (c_idx % 5) * 4
    if c_idx % 2 == 0:
        arr[::step, :, 0] = np.clip(arr[::step, :, 0].astype(np.int16) - 35, 0, 255).astype(np.uint8)
    else:
        arr[:, ::step, 2] = np.clip(arr[:, ::step, 2].astype(np.int16) + 25, 0, 255).astype(np.uint8)
    return arr


def create_synthetic_pathoshift_package(
    out_dir: Path,
    train_per_class: int = 8,
    val_per_class: int = 4,
    size: int = 224,
    seed: int = 42,
) -> Path:
    """Cria o mini-pacote PathoShift-CRC completo em `out_dir`."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    img_root = out_dir / "NCT-CRC-HE-100K-NONORM"
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    train_rows = []
    val_rows = []
    rob_rows = []
    label_rows = []
    rob_seed = 20261113

    for c_idx, cls in enumerate(CLASSES):
        cls_dir = img_root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)

        for i in range(train_per_class):
            fname = f"{cls}-TR{i:04d}.tif"
            rel_path = f"NCT-CRC-HE-100K-NONORM/{cls}/{fname}"
            img_id = f"{cls}_{cls}-TR{i:04d}"
            Image.fromarray(_synth_tile(cls, c_idx, rng, size=size)).save(cls_dir / fname)
            train_rows.append([img_id, rel_path, cls, "train"])
            label_rows.append([img_id, cls, "train"])

        for j in range(val_per_class):
            fname = f"{cls}-VA{j:04d}.tif"
            rel_path = f"NCT-CRC-HE-100K-NONORM/{cls}/{fname}"
            img_id = f"{cls}_{cls}-VA{j:04d}"
            Image.fromarray(_synth_tile(cls, c_idx, rng, size=size)).save(cls_dir / fname)
            val_rows.append([img_id, rel_path, cls, "validation"])
            label_rows.append([img_id, cls, "validation"])

            pert_name, pert_params = PERTURBATIONS[(c_idx * val_per_class + j) % len(PERTURBATIONS)]
            rob_rows.append([
                f"robust_{img_id}",
                img_id,
                rel_path,
                cls,
                pert_name,
                pert_params,
                str(rob_seed),
            ])
            rob_seed += 1

    def _write_csv(path: Path, header, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    _write_csv(manifests_dir / "train.csv", ["image_id", "image_path", "label", "split"], train_rows)
    _write_csv(manifests_dir / "validation.csv", ["image_id", "image_path", "label", "split"], val_rows)
    _write_csv(
        manifests_dir / "robustness.csv",
        ["image_id", "source_image_id", "source_image_path", "label", "perturbation", "parameters", "seed"],
        rob_rows,
    )
    _write_csv(manifests_dir / "labels.csv", ["image_id", "label", "split"], label_rows)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Cria mini-pacote sintético no formato PathoShift-CRC.")
    parser.add_argument("--output", default="./tests/temp_sample_pathoshift", help="Diretório de saída")
    parser.add_argument("--train-per-class", type=int, default=8)
    parser.add_argument("--val-per-class", type=int, default=4)
    args = parser.parse_args()

    out = create_synthetic_pathoshift_package(
        Path(args.output),
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
    )
    print(f"[+] Mini-pacote sintético PathoShift-CRC criado em: {out}")


if __name__ == "__main__":
    main()
