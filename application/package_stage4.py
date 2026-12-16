"""Build the source submission from the Git index, excluding private and generated files."""
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {"README.md", "THIRD_PARTY_NOTICES.md", "download_models.py", ".env.example",
              "Dockerfile", ".dockerignore", "Start_IntentBot.bat", "launch_intentbot.py",
              "publish_space.py", ".gitignore"}
BLOCK = {".joblib", ".safetensors", ".pt", ".pth", ".bin", ".pkl", ".onnx", ".ckpt",
         ".mp4", ".m4a", ".key", ".pem", ".log", ".zip", ".sqlite3", ".pyc"}


def build():
    target = ROOT / "IntentBot-Submission.zip"
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().strip("\0").split("\0")
    members = []
    for name in paths:
        path = ROOT / name
        if not (name.startswith(("source_code/", "application/", "tests/", "docs/", "licenses/", "web/"))
                or name in ROOT_FILES or (name.startswith("STAGE") and name.endswith("_RESULTS.md"))):
            continue
        if (path.suffix.lower() in BLOCK or path.is_symlink() or ROOT not in path.resolve().parents
                or (path.name.startswith(".env") and name != ".env.example")
                or path.name in {"credentials.json", "secrets.toml"}):
            raise ValueError(f"Check unexpected tracked file: {name}")
        members.append(name)
    required = ROOT_FILES | {"application/main.py", "application/app.py", "application/README.md",
                              "application/model_sha256.json", "source_code/stage3_results/oos_thresholds.json"}
    if required.difference(members):
        raise RuntimeError(f"Missing tracked files: {required.difference(members)}")
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for name in members:
            z.write(ROOT / name, name)
    with ZipFile(target) as z:
        if z.testzip():
            raise RuntimeError("Archive integrity check failed")
    print(target, len(members), "files")


if __name__ == "__main__":
    build()
