"""
The python blocks of the documentation run without error.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]

# Fenced block opened by ```python, with optional words after the language (notest)
PYTHON_BLOCK = re.compile(r"^```python([^\n]*)\n(.*?)^```", re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize(
    "path", DOCS, ids=lambda path: path.relative_to(ROOT).as_posix()
)
def test_doc_python_blocks_run(path: Path):
    """The python blocks of a doc run in order, in one namespace, as a reader following it would run them. A block
    opened with ```python notest is skipped."""
    text = path.read_text()
    namespace: dict = {}
    for block in PYTHON_BLOCK.finditer(text):
        options, code = block.groups()
        if "notest" in options.split():
            continue
        # Padding with the preceding lines gives tracebacks the line numbers of the doc
        line = text.count("\n", 0, block.start(2))
        exec(compile("\n" * line + code, str(path), "exec"), namespace)  # noqa: S102
