"""Sphinx configuration for the dafits documentation."""

from __future__ import annotations

import importlib.metadata

project = "dafits"
copyright = "2026, Alec Thomson"
author = "Alec Thomson"
version = release = importlib.metadata.version("dafits")

extensions = [
    "myst_nb",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "autoapi.extension",
]

autoapi_type = "python"
autoapi_dirs = ["../dafits"]
autoapi_member_order = "groupwise"
autoapi_keep_files = False
autoapi_root = "api"
autoapi_add_toctree_entry = False
autoapi_options = ["members", "show-inheritance", "show-module-summary"]

exclude_patterns = ["_build", "**.ipynb_checkpoints", ".DS_Store"]

html_theme = "furo"
html_title = f"dafits {release}"

myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3

# The guide pages run at build time, so their output is what the code does now
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_merge_streams = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable", None),
    "dask": ("https://docs.dask.org/en/stable", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable", None),
}
