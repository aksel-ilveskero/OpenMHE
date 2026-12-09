"""Shared test fixtures."""

import gc

import pytest

import openmhe as mhe


@pytest.fixture(autouse=True)
def _isolate_generated_solver():
    """Every solver shares the ``openmhe_mhe`` library name; drop stale solvers
    and the C driver's global handles so the next test binds fresh symbols."""
    yield
    gc.collect()
    mhe.unload_c_libs()
