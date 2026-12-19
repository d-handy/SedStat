"""Tests for the Rust extension module built by maturin."""

from __future__ import annotations

import importlib


def test_extension_module_is_importable() -> None:
    module = importlib.import_module("sedstat._core")
    assert module.__name__ == "sedstat._core"
