"""Create the brief-shaped ZIP while excluding caches and transient Python files."""
from __future__ import annotations

from pathlib import Path
import zipfile

import config


def archive_path_for(path: Path) -> str:
    rel = path.relative_to(config.ROOT)
    return (Path(f"{config.GROUP_NAME}_ML_Project") / rel).as_posix()


def include_file(path: Path) -> bool:
    rel_parts = path.relative_to(config.ROOT).parts
    if any(part in {"__pycache__", ".ipynb_checkpoints", ".git"} for part in rel_parts):
        return False
    if path.suffix == ".pyc":
        return False
    if path.name.startswith(("~$", ".")):
        return False
    if any(part in {".mplconfig", ".ipython", ".jupyter_runtime", ".jupyter_config"} for part in rel_parts):
        return False
    return True


def build_zip() -> Path:
    out = config.ROOT / f"{config.GROUP_NAME}_ML_Project.zip"
    roots = [
        config.ROOT / "Code", config.ROOT / "Dataset", config.ROOT / "Report",
        config.ROOT / "Presentation",
    ]
    files = [p for folder in roots for p in folder.rglob("*") if p.is_file() and include_file(p)]
    files += [config.ROOT / "README.md", config.ROOT / "Links.txt", config.ROOT / "requirements.txt"]
    if not (config.ROOT / "Code" / "requirements.txt").exists():
        raise FileNotFoundError("Code/requirements.txt is required by the project folder structure")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(set(files)):
            archive.write(path, archive_path_for(path))
    with zipfile.ZipFile(out) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP integrity check failed at {bad}")
    size_mb = out.stat().st_size / (1024 * 1024)
    if size_mb >= 100:
        raise RuntimeError(f"Submission ZIP is {size_mb:.2f} MiB; reduce included outputs per guide")
    print(f"Created {out.name}: {size_mb:.2f} MiB, {len(files)} files")
    return out


if __name__ == "__main__":
    build_zip()
