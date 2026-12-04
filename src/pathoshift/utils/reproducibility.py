"""
reproducibility.py — Reprodutibilidade, inventário de hardware/ambiente e verificação de congelamento.
"""

import hashlib
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fixa todas as sementes de aleatoriedade relevantes."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))


def _detect_cpu_model() -> str:
    """Obtém modelo de CPU em Linux/Android/macOS/Windows sem dependências externas."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for key in ("model name", "Hardware", "Processor"):
                for line in text.splitlines():
                    if line.lower().startswith(key.lower()) and ":" in line:
                        val = line.split(":", 1)[1].strip()
                        if val:
                            return val
        except Exception:
            pass
    proc = platform.processor() or platform.machine()
    return proc or "unknown"


def _detect_ram_gb() -> Optional[float]:
    """Obtém memória RAM total em GiB de forma portável."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024.0 ** 3), 2)
    except Exception:
        return None


def get_environment_info() -> Dict[str, Any]:
    """
    Captura versões do SO, Python, hardware (CPU/RAM/GPU) e bibliotecas científicas
    conforme exigido na Seção 11.4 do enunciado.
    """
    info: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "cpu_model": _detect_cpu_model(),
        "ram_total_gb": _detect_ram_gb(),
        "gpu_available": False,
        "gpu_used": False,
        "execution_mode": "CPU-only",
        "numpy_version": np.__version__,
    }

    pkg_map = {
        "sklearn_version": "sklearn",
        "opencv_version": "cv2",
        "skimage_version": "skimage",
        "scipy_version": "scipy",
        "pillow_version": "PIL",
        "pandas_version": "pandas",
        "joblib_version": "joblib",
    }
    for key, mod_name in pkg_map.items():
        try:
            mod = __import__(mod_name)
            info[key] = getattr(mod, "__version__", "installed")
        except ImportError:
            info[key] = "not_installed"

    return info


def sha256_file(path: Union[str, Path]) -> str:
    """Calcula hash SHA-256 de um arquivo para auditoria de congelamento."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(repo_dir: Union[str, Path] = ".") -> str:
    """Retorna o hash do commit Git atual (ou 'unknown' fora de repositório Git)."""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"
