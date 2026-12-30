"""Install a pinned working copy, with no changes to any external repository."""
import gzip
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REV = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
PATCH = ROOT / "tools/tinyasr_bg512.patch"


def prepare():
    vendor = ROOT / "vendor"
    vendor.mkdir(exist_ok=True)
    target = vendor / "tinyasr"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=vendor) as tmp:
            src = Path(tmp) / "tinyasr"
            subprocess.run(["git", "init", "-q", src], check=True)
            def git(*args):
                subprocess.run(["git", "-C", src, *args], check=True)
            git("remote", "add", "origin", "https://github.com/dkaraush/tinyasr.git")
            git("config", "core.autocrlf", "false")
            git("sparse-checkout", "set", "--no-cone", "/src/", "/Cargo.toml", "/LICENSE",
                "/README.md", "/models/en-ru-uk.tzf.gz", "/models/silero_vad.onnx.gz")
            git("fetch", "--depth=1", "--filter=blob:none", "origin", REV)
            git("checkout", "--detach", REV)
            git("apply", "--check", PATCH)
            git("apply", PATCH)
            src.rename(target)
    rev = subprocess.check_output(["git", "-C", target, "rev-parse", "HEAD"], text=True).strip()
    if rev != REV:
        raise SystemExit("Unexpected TinyASR revision. Use a fresh project directory.")
    subprocess.run(["git", "-C", target, "apply", "--reverse", "--check", PATCH], check=True)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for name in ("en-ru-uk.tzf", "silero_vad.onnx"):
        model = models / name
        if not model.exists():
            with tempfile.TemporaryDirectory(dir=models) as tmp:
                output = Path(tmp) / name
                with gzip.open(target / "models" / (name + ".gz"), "rb") as src, output.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                output.rename(model)
    print("TinyASR and Silero VAD ready.")


if __name__ == "__main__":
    prepare()
