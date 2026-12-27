"""The Python examples in README.md run and print what the README shows."""

from __future__ import annotations

import re
import runpy
import shutil
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_README = _ROOT / "README.md"
_EXAMPLES = _ROOT / "examples"
_SKIP_MARKER = "<!-- readme-test: skip -->"
_FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.MULTILINE | re.DOTALL)


def _python_blocks() -> list[pytest.param]:
    text = _README.read_text(encoding="utf-8")
    fences = list(_FENCE.finditer(text))
    blocks = []
    for i, fence in enumerate(fences):
        if fence.group(1) != "python":
            continue
        line = text.count("\n", 0, fence.start()) + 1
        before = text[: fence.start()].rstrip().splitlines()
        skipped = bool(before) and before[-1].strip() == _SKIP_MARKER
        expected = None
        following = fences[i + 1] if i + 1 < len(fences) else None
        if (
            following is not None
            and following.group(1) == "text"
            and not text[fence.end() : following.start()].strip()
        ):
            expected = following.group(2)
        marks = [pytest.mark.skip(reason="marked readme-test: skip")] if skipped else []
        blocks.append(pytest.param(fence.group(2), expected, id=f"line-{line}", marks=marks))
    return blocks


@pytest.mark.parametrize(("code", "expected"), _python_blocks())
def test_readme_block(
    code: str,
    expected: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shutil.copytree(_EXAMPLES, tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    exec(compile(code, str(_README), "exec"), {"__name__": "__readme__"})
    if expected is not None:
        assert capsys.readouterr().out == expected


def test_readme_has_python_blocks() -> None:
    assert len(_python_blocks()) >= 3


def test_example_csv_is_reproducible(tmp_path: Path) -> None:
    write = runpy.run_path(str(_EXAMPLES / "make_sieve_pipette.py"))["write"]
    written = tmp_path / "sieve_pipette.csv"
    write(written)
    assert written.read_bytes() == (_EXAMPLES / "sieve_pipette.csv").read_bytes()
