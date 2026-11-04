from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.core.config import Settings, get_settings

_SETTINGS_ENV_NAMES = frozenset(name.upper() for name in Settings.model_fields)


@pytest.fixture(autouse=True)
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Strip host variables that map onto Settings and run from an empty directory.

    Running from ``tmp_path`` keeps a stray ``.env`` out of the tests and makes the
    relative default paths (``data/``...) land in a throwaway directory.
    """
    for key in list(os.environ):
        if key.upper() in _SETTINGS_ENV_NAMES:
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
