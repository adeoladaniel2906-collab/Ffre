import pytest

from oracle.cli import build_parser


def test_video_track_color_cli_parses_configuration() -> None:
    args = build_parser().parse_args([
        "video",
        "track-color",
        "sample.mp4",
        "--hsv-lower",
        "20", "80", "90",
        "--hsv-upper",
        "35", "255", "255",
        "--label",
        "yellow-ball",
        "--min-area",
        "42",
        "--stride",
        "3",
    ])
    assert args.command == "video"
    assert args.video_command == "track-color"
    assert args.file == "sample.mp4"
    assert args.hsv_lower == [20, 80, 90]
    assert args.hsv_upper == [35, 255, 255]
    assert args.label == "yellow-ball"
    assert args.min_area == 42
    assert args.stride == 3


def test_video_inspect_cli_remains_available() -> None:
    args = build_parser().parse_args(["video", "inspect", "sample.mp4"])
    assert args.video_command == "inspect"


def test_video_track_color_emits_frame_json_and_summary(monkeypatch, capsys) -> None:
    import json
    import sys

    from oracle.models import BoundingBox2D, FrameObservation
    from oracle.pipeline import ProcessedFrame
    from oracle.tracking import TrackSnapshot
    from oracle.image_motion import ImageMotionState
    import oracle.pipeline

    observation = FrameObservation(
        timestamp_s=0.0,
        frame_index=0,
        width_px=100,
        height_px=80,
        objects=(),
    )
    track = TrackSnapshot(
        track_id="track-000001",
        label="red-marker",
        bbox=BoundingBox2D(10, 20, 20, 30),
        last_timestamp_s=0.0,
        last_frame_index=0,
        missed_frames=0,
    )
    motion = ImageMotionState(
        track_id="track-000001",
        label="red-marker",
        timestamp_s=0.0,
        center_px=(15.0, 25.0),
        velocity_px_s=None,
        acceleration_px_s2=None,
    )
    monkeypatch.setattr(
        oracle.pipeline,
        "analyze_video",
        lambda *args, **kwargs: iter((ProcessedFrame(observation, (track,), (motion,)),)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["oracle", "video", "track-color", "clip.mp4"],
    )

    from oracle.cli import main

    assert main() == 0
    lines = capsys.readouterr().out.strip().splitlines()
    frame_record = json.loads(lines[0])
    summary = json.loads(lines[1])["summary"]
    assert frame_record["motion"][0]["center_px"] == [15.0, 25.0]
    assert frame_record["tracks"][0]["track_id"] == "track-000001"
    assert summary == {
        "processed_frames": 1,
        "detections": 0,
        "unique_track_ids": 1,
        "configuration": {
            "detector": "hsv-color",
            "hsv_lower": [0, 120, 70],
            "hsv_upper": [10, 255, 255],
            "label": "coloured-object",
            "min_area_px": 100.0,
            "stride": 1,
        },
    }


def test_bounce_simulation_cli_runs_and_reports_contact(monkeypatch, capsys) -> None:
    import json
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "oracle",
            "simulate",
            "bounce",
            "--height", "0.5",
            "--vertical-velocity", "-2",
            "--radius", "0.5",
            "--restitution", "1",
            "--duration", "0.2",
            "--step", "0.1",
        ],
    )
    from oracle.cli import main

    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["sample_count"] == 3
    assert output["summary"]["contact_count"] == 1
    assert output["parameters"]["sphere_radius_m"] == 0.5
    assert output["parameters"]["restitution"] == 1.0
    assert output["states"][1]["velocity_mps"][1] > 0


def test_inspect_cli_validates_full_world_state_document(tmp_path, monkeypatch, capsys) -> None:
    import json
    import sys

    path = tmp_path / "world.json"
    path.write_text(
        json.dumps({
            "timestamp_s": 1.0,
            "objects": [{
                "object_id": "ball-1",
                "label": "ball",
                "timestamp_s": 1.0,
                "position_m": [0.0, 1.0, 0.0],
                "velocity_mps": [0.0, -1.0, 0.0],
            }],
            "metadata": {"experiment": "drop-test"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["oracle", "inspect", str(path)])
    from oracle.cli import main

    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "status": "valid",
        "schema_version": 1,
        "timestamp_s": 1.0,
        "object_count": 1,
        "coordinate_frame": "world",
    }


def test_inspect_cli_rejects_invalid_object_state(tmp_path, monkeypatch, capsys) -> None:
    import sys

    path = tmp_path / "invalid-world.json"
    path.write_text(
        '{"timestamp_s": 1.0, "objects": [{"object_id": "ball-1", '
        '"label": "ball", "timestamp_s": 1.0, "position_m": [0, 1]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["oracle", "inspect", str(path)])
    from oracle.cli import main

    assert main() == 2
    assert "three coordinates" in capsys.readouterr().err


def test_inspect_cli_rejects_non_string_object_identity(tmp_path, monkeypatch, capsys) -> None:
    import sys

    path = tmp_path / "bad-identity.json"
    path.write_text(
        '{"timestamp_s": 1.0, "objects": [{"object_id": null, '
        '"label": "ball", "timestamp_s": 1.0, "position_m": [0, 1, 0]}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["oracle", "inspect", str(path)])
    from oracle.cli import main

    assert main() == 2
    assert "must be strings" in capsys.readouterr().err


def test_evaluate_cli_reports_prediction_error(tmp_path, monkeypatch, capsys) -> None:
    import json
    import sys

    predictions = tmp_path / "predicted.json"
    observations = tmp_path / "observed.json"
    predicted_state = {
        "timestamp_s": 2.0,
        "objects": [{
            "object_id": "ball-1",
            "label": "ball",
            "timestamp_s": 2.0,
            "position_m": [1.0, 0.0, 0.0],
        }],
    }
    observed_state = {
        "timestamp_s": 2.0,
        "objects": [{
            "object_id": "ball-1",
            "label": "ball",
            "timestamp_s": 2.0,
            "position_m": [0.0, 0.0, 0.0],
        }],
    }
    predictions.write_text(json.dumps(predicted_state), encoding="utf-8")
    observations.write_text(json.dumps(observed_state), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["oracle", "evaluate", str(predictions), str(observations)],
    )
    from oracle.cli import main

    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matched_objects"] == 1
    assert report["mean_error_m"] == 1.0
    assert report["rmse_m"] == 1.0
    assert report["max_error_m"] == 1.0


def test_bundled_world_state_examples_are_evaluable(monkeypatch, capsys) -> None:
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    predicted = root / "examples" / "predicted_world.json"
    observed = root / "examples" / "observed_world.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["oracle", "evaluate", str(predicted), str(observed)],
    )
    from oracle.cli import main

    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matched_objects"] == 2
    assert report["mean_error_m"] == pytest.approx(0.1)
    assert report["rmse_m"] == pytest.approx((0.01) ** 0.5)
    assert report["max_error_m"] == pytest.approx(0.1)


def test_predict_cli_advances_world_state(tmp_path, monkeypatch, capsys) -> None:
    import json
    import sys

    path = tmp_path / "source.json"
    path.write_text(
        json.dumps({
            "timestamp_s": 1.0,
            "objects": [{
                "object_id": "ball-1",
                "label": "ball",
                "timestamp_s": 1.0,
                "position_m": [0.0, 2.0, 0.0],
                "velocity_mps": [0.0, 3.0, 0.0],
            }],
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "oracle",
            "predict",
            str(path),
            "--target-time",
            "2",
            "--default-acceleration",
            "0", "0", "0",
        ],
    )
    from oracle.cli import main

    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    predicted = output["world_state"]
    assert output["model"] == "constant_acceleration"
    assert output["parameters"]["target_timestamp_s"] == 2.0
    assert output["parameters"]["default_acceleration_mps2"] == [0.0, 0.0, 0.0]
    assert predicted["schema_version"] == 1
    assert predicted["timestamp_s"] == 2.0
    assert predicted["objects"][0]["position_m"] == [0.0, 5.0, 0.0]
    assert predicted["objects"][0]["velocity_mps"] == [0.0, 3.0, 0.0]


def test_predict_cli_rejects_non_future_target(tmp_path, monkeypatch, capsys) -> None:
    import sys

    path = tmp_path / "source.json"
    path.write_text('{"timestamp_s": 1.0, "objects": []}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["oracle", "predict", str(path), "--target-time", "1"],
    )
    from oracle.cli import main

    assert main() == 2
    assert "later than the source" in capsys.readouterr().err


def test_evaluate_cli_rejects_different_empty_snapshot_timestamps(
    tmp_path, monkeypatch, capsys
) -> None:
    import sys

    predicted = tmp_path / "empty-predicted.json"
    observed = tmp_path / "empty-observed.json"
    predicted.write_text('{"timestamp_s": 1.0, "objects": []}', encoding="utf-8")
    observed.write_text('{"timestamp_s": 2.0, "objects": []}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["oracle", "evaluate", str(predicted), str(observed)],
    )
    from oracle.cli import main

    assert main() == 2
    assert "share a timestamp" in capsys.readouterr().err


def test_video_onnx_cli_parses_model_configuration() -> None:
    args = build_parser().parse_args([
        "video",
        "track-onnx",
        "clip.mp4",
        "model.onnx",
        "--classes",
        "classes.json",
        "--input-size",
        "320", "480",
        "--confidence",
        "0.4",
        "--iou",
        "0.3",
        "--stride",
        "2",
    ])
    assert args.video_command == "track-onnx"
    assert args.file == "clip.mp4"
    assert args.model == "model.onnx"
    assert args.classes == "classes.json"
    assert args.input_size == [320, 480]
    assert args.confidence == 0.4
    assert args.iou == 0.3
    assert args.stride == 2


def test_video_onnx_cli_runs_with_supplied_class_names(
    tmp_path, monkeypatch, capsys
) -> None:
    import json
    import sys

    import oracle.onnx_yolo
    import oracle.pipeline

    classes_file = tmp_path / "classes.json"
    classes_file.write_text(json.dumps(["ball", "cup"]), encoding="utf-8")
    captured = {}

    class FakeDetector:
        def __init__(self, model_path, class_names, **kwargs):
            captured["model_path"] = model_path
            captured["class_names"] = class_names
            captured["kwargs"] = kwargs

    monkeypatch.setattr(oracle.onnx_yolo, "YOLOv8ONNXDetector", FakeDetector)
    monkeypatch.setattr(oracle.pipeline, "analyze_video", lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "oracle",
            "video",
            "track-onnx",
            "clip.mp4",
            "model.onnx",
            "--classes",
            str(classes_file),
        ],
    )
    from oracle.cli import main

    assert main() == 0
    assert captured["model_path"] == "model.onnx"
    assert captured["class_names"] == ("ball", "cup")
    assert captured["kwargs"]["input_size"] == (640, 640)
    assert json.loads(capsys.readouterr().out)["summary"]["processed_frames"] == 0


def test_inspect_cli_rejects_unsupported_schema_version(tmp_path, monkeypatch, capsys) -> None:
    import json
    import sys

    path = tmp_path / "future-schema.json"
    path.write_text(
        json.dumps({"schema_version": 2, "timestamp_s": 1.0, "objects": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["oracle", "inspect", str(path)])
    from oracle.cli import main

    assert main() == 2
    assert "Unsupported world-state schema version" in capsys.readouterr().err


def test_doctor_reports_optional_dependency_availability(monkeypatch, capsys) -> None:
    import json
    import sys

    monkeypatch.setattr(sys, "argv", ["oracle", "doctor"])
    from oracle.cli import main

    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["core"] == "available"
    assert isinstance(report["optional"]["vision"], bool)
    assert isinstance(report["optional"]["onnx_runtime"], bool)
    assert report["optional"]["onnx_dependencies_available"] == (
        report["optional"]["vision"] and report["optional"]["onnx_runtime"]
    )


def test_two_sphere_simulation_cli_runs_and_reports_collision(
    monkeypatch, capsys
) -> None:
    import json
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "oracle",
            "simulate",
            "pair",
            "--a-position", "0", "0", "0",
            "--a-velocity", "1", "0", "0",
            "--b-position", "1.5", "0", "0",
            "--b-velocity", "-1", "0", "0",
            "--a-radius", "0.5",
            "--b-radius", "0.5",
            "--restitution", "1",
            "--duration", "0.4",
            "--step", "0.1",
        ],
    )
    from oracle.cli import main

    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["sample_count"] == 5
    assert output["summary"]["contact_count"] == 1
    assert output["states_a"][3]["velocity_mps"] == [-1.0, 0.0, 0.0]
    assert output["states_b"][3]["velocity_mps"] == [1.0, 0.0, 0.0]
    assert output["parameters"]["restitution"] == 1.0
