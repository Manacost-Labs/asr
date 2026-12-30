"""Install a pinned working copy, with no changes to any external repository."""
import gzip
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REV = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
PATCH = ROOT / "tools/tinyasr_catalog.patch"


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
    check = ["git", "-C", target, "apply", "--reverse", "--check"]
    if subprocess.run([*check, PATCH], capture_output=True).returncode:
        # Upgrade the previous 512-phrase patch only on an otherwise pristine checkout.
        old = ROOT / "tools/tinyasr_bg512.patch"
        expected = subprocess.check_output(["git","-C",target,"show","HEAD:src/context.rs"])
        older = expected.replace(b"take(MAX_PHRASES * 2)", b"take(512)")
        if (target/"src/context.rs").read_bytes() != older:
            raise SystemExit("Local TinyASR checkout differs. Please use a fresh vendor directory.")
        for path in ("session.rs","model.rs","lib.rs"):
            if (target/"src"/path).read_bytes() != subprocess.check_output(["git","-C",target,"show","HEAD:src/"+path]):
                raise SystemExit("Local edits to TinyASR detected.")
        subprocess.run(["git","-C",target,"apply","--reverse",old],check=True)
        subprocess.run(["git","-C",target,"apply",PATCH],check=True)
    subprocess.run([*check, PATCH], check=True)
    front = ROOT / "tools/tinyasr_frontend.patch"
    network=ROOT / "tools/tinyasr_network.patch"
    if subprocess.run([*check,network],capture_output=True).returncode:
        if subprocess.run([*check,front],capture_output=True).returncode:
            subprocess.run(["git","-C",target,"apply","--check",front],check=True)
            subprocess.run(["git","-C",target,"apply",front],check=True)
        subprocess.run(["git","-C",target,"apply",network],check=True)
    subprocess.run([*check,network],check=True)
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
