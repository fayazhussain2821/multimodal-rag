from __future__ import annotations

import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _project_table() -> dict[str, object]:
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)["project"]


def _requirements() -> list[Requirement]:
    return [Requirement(raw) for raw in _project_table()["dependencies"]]  # type: ignore[union-attr]


def test_interpreter_meets_requires_python() -> None:
    spec = SpecifierSet(str(_project_table()["requires-python"]))
    running = ".".join(str(part) for part in sys.version_info[:3])

    assert running in spec


@pytest.mark.parametrize("requirement", _requirements(), ids=lambda req: req.name)
def test_declared_dependency_is_installed_and_satisfies_floor(requirement: Requirement) -> None:
    try:
        installed = version(requirement.name)
    except PackageNotFoundError:
        pytest.fail(f"{requirement.name} is declared in pyproject.toml but not installed")

    assert requirement.specifier.contains(installed, prereleases=True), (
        f"{requirement.name} {installed} does not satisfy {requirement.specifier}"
    )


async def test_async_tests_run_without_explicit_marker() -> None:
    import asyncio

    await asyncio.sleep(0)
