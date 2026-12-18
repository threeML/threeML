import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


_test_environment = None
_test_directory = None


def pytest_addoption():
    # Initial conftests below this one can import threeML before pytest_configure.
    # Set paths before either threeML or astromodels opens its log files.
    global _test_environment, _test_directory
    _test_environment = pytest.MonkeyPatch()
    _test_directory = TemporaryDirectory(prefix="threeml-tests-")
    root = Path(_test_directory.name)
    for package in ("threeml", "astromodels"):
        config_directory = root / package
        config_directory.mkdir()
        (config_directory / "test.yml").write_text(
            json.dumps({"logging": {"path": str(config_directory / "logs")}}),
            encoding="utf-8",
        )
        _test_environment.setenv(f"{package.upper()}_CONFIG", str(config_directory))
    if "NUMBA_CACHE_DIR" not in os.environ:
        _test_environment.setenv("NUMBA_CACHE_DIR", str(root / "numba"))


def pytest_unconfigure():
    _test_environment.undo()
    _test_directory.cleanup()
