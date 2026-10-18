r"""Tamper evidence for a compiled release.

``scripts/build_release.py`` writes ``MANIFEST.sha256`` beside the application and
``main.py`` checks it before the models load, so a build whose code or weights were
edited refuses to run instead of quietly recording attendance with someone else's rules.
A development checkout has no manifest, so this stays invisible while the source is
being edited.

Being honest about what it is: compiled ``.pyc`` without source is not encryption, and a
specialist with a decompiler can read it. What nobody can do without the source is edit
it, and this makes an edited build stop working.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

NAME = "MANIFEST.sha256"
COMMENT = "#"
CHUNK = 1 << 20


def manifest_file(base: Path | str) -> Path:
    return Path(base) / NAME


def digest(path: Path | str) -> str:
    """sha256 of a file, streamed so a 20 MB weight costs no memory."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def entries(base: Path | str) -> list[tuple[str, int, str]]:
    """Read the manifest: (sha256, bytes, name) per shipped file, in ship order."""
    path = manifest_file(base)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(COMMENT):
            continue
        columns = line.split("\t")
        if len(columns) != 3:
            continue
        rows.append((columns[0], int(columns[1]), columns[2]))
    return rows


def write(base: Path | str, files: list[Path], *, root: Path | str | None = None) -> Path:
    """Record every file the release ships, with the interpreter it was built for."""
    base, root = Path(base), Path(root or base)
    lines = [f"{COMMENT} face-attendance release manifest",
             f"{COMMENT} built with python {'.'.join(map(str, sys.version_info[:3]))}",
             f"{COMMENT} sha256\tbytes\tname"]
    for path in sorted((Path(item) for item in files), key=lambda item: str(item).lower()):
        resolved = path if path.is_absolute() else root / path
        relative = resolved.relative_to(root).as_posix()
        lines.append(f"{digest(resolved)}\t{resolved.stat().st_size}\t{relative}")
    destination = manifest_file(base)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def verify(base: Path | str) -> list[str]:
    """What is wrong with this build. Empty means it is exactly what was shipped."""
    base = Path(base)
    problems = []
    for expected, size, name in entries(base):
        path = base / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif path.stat().st_size != size:
            problems.append(f"{name} was changed")
        elif digest(path) != expected:
            problems.append(f"{name} was changed")
    return problems
