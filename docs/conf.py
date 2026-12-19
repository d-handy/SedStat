"""Sphinx configuration for the SedStat documentation."""

from __future__ import annotations

from importlib.metadata import version as _version

from pygments.lexers.special import TextLexer
from sphinx.application import Sphinx

project = "SedStat"
author = "Dennis Handy"
copyright = f"2026, {author}"
release = _version("sedstat")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

exclude_patterns = ["_build"]

napoleon_numpy_docstring = False

html_theme = "furo"
html_title = "SedStat"
html_logo = "logo/sedstat-logo.svg"


def setup(app: Sphinx) -> None:
    # The README marks its CSV example as `csv` for GitHub; Pygments has no
    # lexer of that name.
    app.add_lexer("csv", TextLexer)
