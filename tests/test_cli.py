import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

# The CLI eagerly imports the optional settings and scikit-learn model stack.
# Skip cleanly when those extras are absent; all tests run when they are present.
pytest.importorskip("pydantic_settings")
pytest.importorskip("sklearn")

from soccer_edge.cli import app  # noqa: E402
from soccer_edge.models.torch_optional import torch  # noqa: E402

runner = CliRunner()


def test_doctor_command() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "env=dev" in result.stdout


def test_ingest_statsbomb_command() -> None:
    result = runner.invoke(app, ["ingest", "statsbomb", "--path", "data/raw/statsbomb"])
    assert result.exit_code == 0
    assert "loaded" in result.stdout


def test_ingest_metrica_command(tmp_path) -> None:
    (tmp_path / "RawEvents.csv").write_text("event_id,type\n1,pass\n", encoding="utf-8")
    result = runner.invoke(app, ["ingest", "metrica", "--path", str(tmp_path)])
    assert result.exit_code == 0
    assert "loaded" in result.stdout


def test_ingest_soccernet_command(tmp_path) -> None:
    (tmp_path / "labels.json").write_text('[{"label": "pass"}]', encoding="utf-8")
    result = runner.invoke(app, ["ingest", "soccernet", "--path", str(tmp_path)])
    assert result.exit_code == 0
    assert "loaded" in result.stdout


def test_ingest_write_processed_command(tmp_path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "processed"
    source.mkdir()
    (source / "RawEvents.csv").write_text("event_id,type\n1,pass\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["ingest", "write-processed", "--source", str(source), "--output-dir", str(output), "--source-type", "metrica", "--dataset-version", "v1"],
    )
    assert result.exit_code == 0
    assert (output / "metrica_events.parquet").exists()


def test_video_plan_command(tmp_path) -> None:
    licensed_root = tmp_path / "licensed"
    licensed_root.mkdir()
    clip_path = licensed_root / "clip.mp4"
    clip_path.touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,match_id,clip_type,local_path,rights_status,rights_reference\n"
        f"clip,match,full_match,{clip_path},licensed,license-file:///perms/wc2026.pdf\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["video", "plan", "--manifest", str(manifest), "--licensed-root", str(licensed_root)],
    )
    assert result.exit_code == 0
    assert "processable=1" in result.stdout


def test_video_process_command(tmp_path) -> None:
    licensed_root = tmp_path / "licensed"
    licensed_root.mkdir()
    clip = licensed_root / "clip.mp4"
    clip.write_bytes(b"demo")
    output = tmp_path / "video_out"
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,match_id,clip_type,local_path,rights_status,rights_reference\n"
        f"good,match,full_match,{clip},licensed,license-file:///perms/wc2026.pdf\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "video", "process",
            "--input", str(clip),
            "--output-dir", str(output),
            "--frame-count", "1",
            "--manifest", str(manifest),
            "--video-id", "good",
            "--licensed-root", str(licensed_root),
        ],
    )
    assert result.exit_code == 0
    assert (output / "detections.parquet").exists()


def test_video_process_manifest_gate(tmp_path) -> None:
    licensed_root = tmp_path / "licensed"
    licensed_root.mkdir()
    clip = licensed_root / "clip.mp4"
    clip.write_bytes(b"demo")
    output = tmp_path / "video_out"
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,match_id,clip_type,local_path,rights_status,rights_reference\n"
        f"good,match,full_match,{clip},licensed,license-file:///perms/wc2026.pdf\n"
        f"unproven,match,full_match,{clip},licensed,\n",
        encoding="utf-8",
    )

    approved = runner.invoke(
        app,
        [
            "video",
            "process",
            "--input",
            str(clip),
            "--output-dir",
            str(output),
            "--frame-count",
            "1",
            "--manifest",
            str(manifest),
            "--video-id",
            "good",
            "--licensed-root",
            str(licensed_root),
        ],
    )
    assert approved.exit_code == 0
    assert (output / "detections.parquet").exists()

    blocked = runner.invoke(
        app,
        [
            "video",
            "process",
            "--input",
            str(clip),
            "--output-dir",
            str(tmp_path / "blocked"),
            "--frame-count",
            "1",
            "--manifest",
            str(manifest),
            "--video-id",
            "unproven",
            "--licensed-root",
            str(licensed_root),
        ],
    )
    assert blocked.exit_code != 0


def test_train_local_finetune_manifest_gate(tmp_path) -> None:
    licensed_root = tmp_path / "licensed"
    licensed_root.mkdir()
    clip = licensed_root / "clip.mp4"
    clip.write_bytes(b"demo")
    model = tmp_path / "model.pt"
    model.write_bytes(b"demo")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,match_id,clip_type,local_path,rights_status,rights_reference\n"
        f"unproven,match,full_match,{clip},licensed,\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "train",
            "local-finetune",
            "--input",
            str(clip),
            "--object-model-path",
            str(model),
            "--output-dir",
            str(tmp_path / "out"),
            "--manifest",
            str(manifest),
            "--video-id",
            "unproven",
            "--licensed-root",
            str(licensed_root),
        ],
    )
    assert result.exit_code != 0


def test_train_player_ball_manifest_gate(tmp_path) -> None:
    licensed_root = tmp_path / "licensed"
    licensed_root.mkdir()
    clip = licensed_root / "clip.mp4"
    clip.write_bytes(b"demo")
    base = tmp_path / "base.pt"
    base.write_bytes(b"demo")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,match_id,clip_type,local_path,rights_status,rights_reference\n"
        f"unproven,match,full_match,{clip},licensed,\n",
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "train",
            "player-ball",
            "--input",
            str(clip),
            "--base-model",
            str(base),
            "--output-dir",
            str(tmp_path / "out"),
            "--manifest",
            str(manifest),
            "--video-id",
            "unproven",
            "--licensed-root",
            str(licensed_root),
        ],
    )
    assert result.exit_code != 0


def test_features_build_command(tmp_path) -> None:
    output_dir = tmp_path / "state_tables"
    result = runner.invoke(app, ["features", "build", "--output-dir", str(output_dir)])
    assert result.exit_code == 0
    assert (output_dir / "ball_states.parquet").exists()


def test_features_prematch_command(tmp_path) -> None:
    matches = tmp_path / "matches.csv"
    output = tmp_path / "prematch.parquet"
    matches.write_text("match_id,home_team,away_team\nm1,A,B\n", encoding="utf-8")
    result = runner.invoke(app, ["features", "prematch", "--matches", str(matches), "--output", str(output)])
    assert result.exit_code == 0
    assert output.exists()


def test_features_inplay_command(tmp_path) -> None:
    source = tmp_path / "inplay.csv"
    output = tmp_path / "inplay.parquet"
    source.write_text("match_id,timestamp_seconds,speed\nm1,1.0,1.0\nm1,2.0,3.0\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["features", "inplay", "--source", str(source), "--output", str(output), "--columns", "speed"],
    )
    assert result.exit_code == 0
    assert output.exists()


def test_train_simple_command(tmp_path) -> None:
    source = tmp_path / "training.csv"
    output = tmp_path / "simple_model"
    source.write_text("x,label\n0,0\n1,1\n2,1\n-1,0\n", encoding="utf-8")
    result = runner.invoke(app, ["train", "simple", "--source", str(source), "--output-dir", str(output), "--columns", "x"])
    assert result.exit_code == 0
    assert (output / "model.joblib").exists()
    assert (output / "metadata.json").exists()


def test_train_cnn_command(tmp_path) -> None:
    if torch is None:
        pytest.skip("torch is optional")
    source = tmp_path / "samples.npz"
    output = tmp_path / "cnn_model"
    np.savez(source, spatial=np.zeros((2, 1, 3, 8, 8), dtype=np.float32), labels=np.array([0, 1]))
    result = runner.invoke(
        app,
        ["train", "cnn", "--source", str(source), "--output-dir", str(output), "--output-classes", "2", "--epochs", "1", "--batch-size", "1", "--hidden-size", "8"],
    )
    assert result.exit_code == 0
    assert (output / "model.joblib").exists()


def test_model_save_demo_and_registry_commands(tmp_path) -> None:
    output_dir = tmp_path / "bundle"
    result = runner.invoke(app, ["model", "save-demo", "--output-dir", str(output_dir)])
    assert result.exit_code == 0
    assert (output_dir / "model.joblib").exists()
    registry = tmp_path / "registry.csv"
    result = runner.invoke(app, ["model", "registry", "--root-dir", str(tmp_path), "--output", str(registry)])
    assert result.exit_code == 0
    assert registry.exists()


def test_model_evaluate_command(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "match_id,timestamp_seconds,label,prob_0,prob_1,prob_2\n"
        "m1,1.0,0,0.8,0.1,0.1\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["model", "evaluate", "--predictions", str(predictions)])
    assert result.exit_code == 0
    assert "row_count=1" in result.stdout


def test_model_calibration_review_command(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    output_dir = tmp_path / "calibration"
    predictions.write_text("label,prob_0,prob_1,prob_2\n0,0.8,0.1,0.1\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["model", "calibration-review", "--predictions", str(predictions), "--output-dir", str(output_dir)],
    )
    assert result.exit_code == 0
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "calibration.json").exists()


def test_features_player_aggregate_command(tmp_path) -> None:
    stats = pd.DataFrame(
        [
            {"match_id": 1, "player_name": "A", "team_name": "Home", "shots": 2, "goals": 1, "passes": 10, "completed_passes": 8},
            {"match_id": 2, "player_name": "A", "team_name": "Home", "shots": 0, "goals": 0, "passes": 12, "completed_passes": 9},
        ]
    )
    source = tmp_path / "stats.csv"
    stats.to_csv(source, index=False)
    output = tmp_path / "agg.csv"
    result = runner.invoke(
        app,
        ["features", "player-aggregate", "--player-stats", str(source), "--output", str(output)],
    )
    assert result.exit_code == 0
    assert output.exists()
    frame = pd.read_csv(output)
    assert frame.iloc[0]["player_name"] == "A"
    assert frame.iloc[0]["appearances"] == 2
    assert frame.iloc[0]["total_goals"] == 1


def test_features_player_aggregate_requires_input(tmp_path) -> None:
    result = runner.invoke(app, ["features", "player-aggregate", "--output", str(tmp_path / "out.csv")])
    assert result.exit_code != 0


def test_features_player_aggregate_split_by_opponent(tmp_path) -> None:
    stats = pd.DataFrame(
        [
            {"match_id": 1, "player_name": "A", "team_name": "Home", "goals": 1, "passes": 5, "completed_passes": 4},
            {"match_id": 2, "player_name": "A", "team_name": "Home", "goals": 0, "passes": 5, "completed_passes": 3},
            {"match_id": 1, "player_name": "B", "team_name": "Away", "goals": 0, "passes": 2, "completed_passes": 1},
            {"match_id": 2, "player_name": "B", "team_name": "Away", "goals": 0, "passes": 2, "completed_passes": 1},
        ]
    )
    source = tmp_path / "stats.csv"
    stats.to_csv(source, index=False)
    output = tmp_path / "agg.csv"
    result = runner.invoke(
        app,
        ["features", "player-aggregate", "--player-stats", str(source), "--split-by", "opponent", "--output", str(output)],
    )
    assert result.exit_code == 0
    frame = pd.read_csv(output)
    assert "opponent_team" in frame.columns
    assert frame[frame["player_name"] == "A"]["opponent_team"].iloc[0] == "Away"
