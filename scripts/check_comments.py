"""Fail on comments or docstrings over 5 lines, and module docstrings that are not CLI help.

python scripts/check_comments.py [--all]
"""

from __future__ import annotations

import ast
import io
import subprocess
import sys
import tokenize
from pathlib import Path

MAX_LINES = 5
ROOTS = ("ecgmi", "tests", "scripts")
REPO = Path(__file__).resolve().parents[1]


def changed_files() -> list[Path]:
    out = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO, capture_output=True, text=True
    ).stdout
    names = set(out.split()) | set(untracked.split())
    return [REPO / n for n in sorted(names) if n.endswith(".py") and n.split("/")[0] in ROOTS]


def comment_blocks(source: str) -> list[tuple[int, int]]:
    """(first line, length) of each run of consecutive comment-only lines."""
    lines = [t.start[0] for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type == tokenize.COMMENT]
    code_lines = source.splitlines()
    own_line = [n for n in lines if code_lines[n - 1].lstrip().startswith("#")]
    blocks: list[tuple[int, int]] = []
    for n in own_line:
        if blocks and n == blocks[-1][0] + blocks[-1][1]:
            blocks[-1] = (blocks[-1][0], blocks[-1][1] + 1)
        else:
            blocks.append((n, 1))
    return blocks


def check(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    rel = path.relative_to(REPO)
    problems = [f"{rel}:{n}: comment block of {k} lines" for n, k in comment_blocks(source) if k > MAX_LINES]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is None:
                continue
            line = node.body[0].lineno
            if len(doc.strip().splitlines()) > MAX_LINES:
                problems.append(f"{rel}:{line}: docstring of {len(doc.strip().splitlines())} lines")
            if isinstance(node, ast.Module) and "description=__doc__" not in source:
                problems.append(f"{rel}:{line}: module docstring that is not CLI help")
    return problems


def main() -> int:
    files = (
        [p for root in ROOTS for p in sorted((REPO / root).rglob("*.py"))] if "--all" in sys.argv else changed_files()
    )
    problems = [msg for p in files for msg in check(p)]
    print("\n".join(problems) or f"comment gate: {len(files)} files OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
