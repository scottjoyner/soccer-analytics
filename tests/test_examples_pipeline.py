from pathlib import Path

import pytest

# scikit-learn is an optional dependency of the model stack. Skip this module
# cleanly when it is absent; all tests run normally when it is installed.
pytest.importorskip("sklearn")

from soccer_edge.example_pipeline import run_tiny_example_pipeline  # noqa: E402


def test_run_tiny_pipeline(tmp_path) -> None:
    paths = run_tiny_example_pipeline(Path("."), tmp_path / "out")
    assert paths["predictions"].exists()
    assert paths["markdown"].exists()
    assert paths["tensor_samples"].exists()
