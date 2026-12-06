"""Bootstrap just the isolated RAG environment with the verified installed CUDA Torch."""

from importlib.metadata import distribution
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
RAG = Path("C:/RECLAIM-AI-Workspace/.venv-rag")


def main():
    source = distribution("torch")
    if source.version != "2.11.0+cu128" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Run setup with the verified Python 3.11 main CUDA environment")
    python = RAG / "Scripts/python.exe"
    if not python.exists():
        venv.create(RAG, with_pip=True)
    site = RAG / "Lib/site-packages"
    print("Reusing local PyTorch binaries in the separate RAG environment", flush=True)
    for name in ("torch", "torchgen", "functorch", "torch-2.11.0+cu128.dist-info"):
        shutil.copytree(source.locate_file(name), site / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                    "-r", str(ROOT / "requirements-rag.in")], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
