import pandas as pd
import pytest
from typer.testing import CliRunner

# The CLI eagerly imports the optional settings and scikit-learn model stack.
# Skip cleanly when those extras are absent; all tests run when they are present.
pytest.importorskip("pydantic_settings")
pytest.importorskip("sklearn")

from soccer_edge.cli import app  # noqa: E402

runner = CliRunner()


def test_video_catalog_local_command(tmp_path) -> None:
    clip = tmp_path / "clip.mp4"
    manifest = tmp_path / "manifest.csv"
    clip.write_bytes(b"demo")
    result = runner.invoke(
        app,
        [
            "video",
            "catalog-local",
            "--root",
            str(tmp_path),
            "--output",
            str(manifest),
            "--rights-reference",
            "personal-recording://self",
        ],
    )
    assert result.exit_code == 0
    assert manifest.exists()
    frame = pd.read_csv(manifest)
    assert frame.iloc[0]["rights_status"] == "owned"
