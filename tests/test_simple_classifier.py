import pandas as pd
import pytest

# scikit-learn is an optional dependency of the model stack. Skip this module
# cleanly when it is absent; all tests run normally when it is installed.
pytest.importorskip("sklearn")

from soccer_edge.models.simple_classifier import fit_simple_classifier  # noqa: E402


def test_fit_simple_classifier(tmp_path) -> None:
    frame = pd.DataFrame(
        [
            {"x": 0.0, "y": 0},
            {"x": 1.0, "y": 1},
            {"x": 2.0, "y": 1},
            {"x": -1.0, "y": 0},
        ]
    )
    paths = fit_simple_classifier(frame, ["x"], "y", tmp_path / "model")
    assert paths["model"].exists()
    assert paths["metadata"].exists()


def test_fit_simple_classifier_requires_columns(tmp_path) -> None:
    with pytest.raises(ValueError):
        fit_simple_classifier(pd.DataFrame([{"x": 1.0}]), ["missing"], "y", tmp_path)
