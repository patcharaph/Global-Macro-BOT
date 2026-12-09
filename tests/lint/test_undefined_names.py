"""Static guard: no undefined names / use-before-assignment-style slips.

The weekly job is too large to run end-to-end in tests; pyflakes catches the
class of bug that slipped into issue #11 (a name used before it was assigned).
"""
from pathlib import Path

import pytest

pyflakes_api = pytest.importorskip("pyflakes.api")
from pyflakes import reporter as _reporter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "flowmacro"
FATAL = ("undefined name", "referenced before assignment", "local variable")


class _Collect(_reporter.Reporter):
    def __init__(self):
        self.messages = []

    def unexpectedError(self, filename, msg):
        self.messages.append(f"{filename}: {msg}")

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.messages.append(f"{filename}:{lineno}: {msg}")

    def flake(self, message):
        self.messages.append(str(message))


def test_no_undefined_names_in_package():
    rep = _Collect()
    for f in ROOT.rglob("*.py"):
        pyflakes_api.checkPath(str(f), rep)
    bad = [m for m in rep.messages if any(k in m for k in FATAL) or "syntax" in m.lower()]
    assert not bad, "\n".join(bad)
