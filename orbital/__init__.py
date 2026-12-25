"""ORBITAL: a realistic orbital warfare simulator."""
import hashlib
import os
import shutil
from pathlib import Path


def _compiled_cache(root):
    """Folder for compiled physics, named after the source it was compiled from.

    Numba only notices changes to a function's own file, not to the files of functions it calls, so a shared
    folder would silently keep running old physics after an edit. Kept in a short path: see CLAUDE.md.
    """
    digest = hashlib.sha1()
    for f in sorted(Path(__file__).parent.rglob("*.py")):
        text = f.read_bytes()
        if b"njit" in text or f.name == "constants.py":
            digest.update(f.name.encode() + text)
    here = root / digest.hexdigest()[:12]
    here.mkdir(parents=True, exist_ok=True)
    os.utime(here)
    for old in sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)[:-3]:
        shutil.rmtree(old, ignore_errors=True)
    return here


if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = str(_compiled_cache(Path.home() / ".orbital" / "numba_cache"))
