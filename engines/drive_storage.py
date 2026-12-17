from pathlib import Path
from typing import Optional

STORAGE_DIR = Path(".local_storage")


def _ensure_dir() -> Path:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return STORAGE_DIR


def read_markdown_file(filename: str) -> Optional[str]:
    path = _ensure_dir() / Path(filename).name
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def upsert_markdown_file(filename: str, content: str) -> None:
    path = _ensure_dir() / Path(filename).name
    path.write_text(content, encoding="utf-8")


def cleanup_rotating_storage(max_files: int = 30) -> None:
    d = _ensure_dir()
    files = sorted([p for p in d.iterdir() if p.is_file()], key=lambda p: p.stat().st_mtime)
    if len(files) > max_files:
        for old_file in files[: len(files) - max_files]:
            try:
                old_file.unlink()
            except Exception:
                pass
