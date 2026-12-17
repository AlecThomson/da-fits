from __future__ import annotations

import importlib.metadata
import importlib.resources

import dafits as m


def test_version():
    assert importlib.metadata.version("dafits") == m.__version__


def test_package_is_marked_typed():
    assert importlib.resources.files("dafits").joinpath("py.typed").is_file()
