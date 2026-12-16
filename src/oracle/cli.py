"""Command-line entry point for ORACLE."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
from dataclasses import asdict
import json
import sys
from math import isfinite

from oracle import __version__
from oracle.models import ObjectState, WorldState


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oracle",
        description="Observation-grounded world modeling and predictive simulation.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("doctor", help="Check the core installation")
    inspect_parser = subparsers.add_parser("inspect", help="Validate a world-state JSON document")
    inspect_parser.add_argument("file", help="Path to a world-state JSON document")
    predict_parser = subparsers.add_parser(
        "predict", help="Advance a world state with the constant-acceleration model"
    )
    predict_parser.add_argument("file", help="Input world-state JSON file")
    predict_parser.add_argument("--target-time", type=float, required=True)
    predict_parser.add_argument(
        "--default-acceleration", nargs=3, type=float, default=(0.0, 0.0, 0.0),
        metavar=("AX", "AY", "AZ"),
    )
    evaluation_parser = subparsers.add_parser(
        "evaluate", help="Compare predicted and observed world-state JSON files"
    )
    evaluation_parser.add_argument("predictions", help="Predicted world-state JSON file")
    evaluation_parser.add_argument("observations", help="Observed world-state JSON file")
    simulate_parser = subparsers.add_parser(
        "simulate", help="Run a deterministic physics experiment"
    )
    simulate_commands = simulate_parser.add_subparsers(dest="simulation_command")
    bounce = simulate_commands.add_parser(
        "bounce", help="Simulate a sphere bouncing on a floor"
    )
    bounce.add_argument("--height", type=float, default=2.0)
    bounce.add_argument("--vertical-velocity", type=float, default=0.0)
    bounce.add_argument("--gravity", type=float, default=-9.81)
    bounce.add_argument("--radius", type=float, default=0.1)
    bounce.add_argument("--restitution", type=float, default=0.8)
    bounce.add_argument("--duration", type=float, default=2.0)
    bounce.add_argument("--step", type=float, default=1 / 60)
    pair = simulate_commands.add_parser(
        "pair", help="Simulate two colliding spheres"
    )
    pair.add_argument("--a-position", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    pair.add_argument("--a-velocity", nargs=3, type=float, default=(1.0, 0.0, 0.0))
    pair.add_argument("--a-radius", type=float, default=0.5)
    pair.add_argument("--a-mass", type=float, default=1.0)
    pair.add_argument("--b-position", nargs=3, type=float, default=(1.5, 0.0, 0.0))
    pair.add_argument("--b-velocity", nargs=3, type=float, default=(-1.0, 0.0, 0.0))
    pair.add_argument("--b-radius", type=float, default=0.5)
    pair.add_argument("--b-mass", type=float, default=1.0)
    pair.add_argument("--acceleration", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    pair.add_argument("--restitution", type=float, default=0.8)
    pair.add_argument("--duration", type=float, default=1.0)
    pair.add_argument("--step", type=float, default=1 / 60)
    video_parser = subparsers.add_parser("video", help="Inspect and decode video files")
    video_commands = video_parser.add_subparsers(dest="video_command")
    video_inspect = video_commands.add_parser("inspect", help="Report video stream metadata")
    video_inspect.add_argument("file", help="Path to a video file")
    video_track = video_commands.add_parser(
        "track-color", help="Detect and track a configured HSV colour through a video"
    )
    video_track.add_argument("file", help="Path to a video file")
    video_track.add_argument("--hsv-lower", nargs=3, type=int, default=(0, 120, 70),
                             metavar=("H", "S", "V"))
    video_track.add_argument("--hsv-upper", nargs=3, type=int, default=(10, 255, 255),
                             metavar=("H", "S", "V"))
    video_track.add_argument("--label", default="coloured-object")
    video_track.add_argument("--min-area", type=float, default=100.0)
    video_track.add_argument("--stride", type=int, default=1)
    video_onnx = video_commands.add_parser(
        "track-onnx", help="Detect and track objects with a YOLOv8-style ONNX model"
    )
    video_onnx.add_argument("file", help="Path to a video file")
    video_onnx.add_argument("model", help="Path to a compatible ONNX model")
    video_onnx.add_argument("--classes", required=True, help="JSON array of class names")
    video_onnx.add_argument(
        "--input-size", nargs=2, type=int, default=(640, 640),
        metavar=("WIDTH", "HEIGHT"),
    )
    video_onnx.add_argument("--confidence", type=float, default=0.25)
    video_onnx.add_argument("--iou", type=float, default=0.45)
    video_onnx.add_argument("--stride", type=int, default=1)
    return parser


def _world_state_from_document(document: object) -> WorldState:
    """Parse untrusted JSON data into validated domain objects."""
    if not isinstance(document, dict):
        raise TypeError("Top-level JSON value must be an object")
    schema_version = document.get("schema_version", 1)
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError(f"Unsupported world-state schema version: {schema_version!r}")
    required = {"timestamp_s", "objects"}
    missing = required.difference(document)
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")
    if not isinstance(document["objects"], list):
        raise TypeError("'objects' must be a JSON array")
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise TypeError("'metadata' must be a JSON object")

    objects = []
    object_fields = {"object_id", "label", "timestamp_s", "position_m"}
    for index, item in enumerate(document["objects"]):
        if not isinstance(item, dict):
            raise TypeError(f"objects[{index}] must be a JSON object")
        missing_fields = object_fields.difference(item)
        if missing_fields:
            names = ", ".join(sorted(missing_fields))
            raise ValueError(f"objects[{index}] missing required fields: {names}")
        if not isinstance(item["object_id"], str) or not isinstance(item["label"], str):
            raise TypeError(f"objects[{index}] object_id and label must be strings")
        coordinate_frame = item.get("coordinate_frame", "world")
        if not isinstance(coordinate_frame, str):
            raise TypeError(f"objects[{index}] coordinate_frame must be a string")
        objects.append(ObjectState(
            object_id=item["object_id"],
            label=item["label"],
            timestamp_s=item["timestamp_s"],
            position_m=tuple(item["position_m"]),
            velocity_mps=(
                tuple(item["velocity_mps"])
                if item.get("velocity_mps") is not None
                else None
            ),
            acceleration_mps2=(
                tuple(item["acceleration_mps2"])
                if item.get("acceleration_mps2") is not None
                else None
            ),
            confidence=item.get("confidence", 1.0),
            coordinate_frame=coordinate_frame,
        ))
    return WorldState(
        timestamp_s=document["timestamp_s"],
        objects=tuple(objects),
        metadata=metadata,
    )


def _load_world_state(path: str) -> WorldState:
    with open(path, encoding="utf-8") as stream:
        return _world_state_from_document(json.load(stream))


def _stream_video_analysis(
    path: str,
    detector: object,
    stride: int,
    configuration: dict[str, object] | None = None,
) -> int:
    """Emit newline-delimited frame detections, tracks, motion, and a summary."""
    from oracle.pipeline import analyze_video

    frame_count = 0
    detection_count = 0
    track_ids: set[str] = set()
    for result in analyze_video(path, detector, stride=stride):
        frame_count += 1
        detection_count += len(result.observation.objects)
        track_ids.update(track.track_id for track in result.tracks)
        print(json.dumps({
            "frame_index": result.observation.frame_index,
            "timestamp_s": result.observation.timestamp_s,
            "detections": [
                {
                    "label": item.label,
                    "confidence": item.confidence,
                    "bbox": asdict(item.bbox),
                }
                for item in result.observation.objects
            ],
            "motion": [
                {
                    "track_id": state.track_id,
                    "center_px": state.center_px,
                    "velocity_px_s": state.velocity_px_s,
                    "acceleration_px_s2": state.acceleration_px_s2,
                }
                for state in result.motion
            ],
            "tracks": [
                {
                    "track_id": track.track_id,
                    "label": track.label,
                    "missed_frames": track.missed_frames,
                }
                for track in result.tracks
            ],
        }))
    print(json.dumps({
        "summary": {
            "processed_frames": frame_count,
            "detections": detection_count,
            "unique_track_ids": len(track_ids),
            "configuration": configuration or {},
        }
    }))
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        vision_available = (
            find_spec("numpy") is not None and find_spec("cv2") is not None
        )
        onnx_available = find_spec("onnxruntime") is not None
        print(json.dumps({
            "status": "ok",
            "version": __version__,
            "core": "available",
            "optional": {
                "vision": vision_available,
                "onnx_runtime": onnx_available,
                "onnx_dependencies_available": vision_available and onnx_available,
            },
        }, indent=2))
        return 0

    if args.command == "inspect":
        try:
            world = _load_world_state(args.file)
            coordinate_frame = (
                world.objects[0].coordinate_frame if world.objects else None
            )
            print(json.dumps({
                "status": "valid",
                "schema_version": 1,
                "timestamp_s": world.timestamp_s,
                "object_count": len(world.objects),
                "coordinate_frame": coordinate_frame,
            }, indent=2))
            return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2



    if args.command == "predict":
        try:
            from oracle.dynamics import ConstantAccelerationModel

            world = _load_world_state(args.file)
            if not isfinite(args.target_time) or args.target_time <= world.timestamp_s:
                raise ValueError(
                    "Target time must be finite and later than the source snapshot"
                )
            model = ConstantAccelerationModel(
                tuple(args.default_acceleration)
            )
            predicted_objects = tuple(
                model.advance(item, args.target_time) for item in world.objects
            )
            metadata = dict(world.metadata)
            prediction_parameters = {
                "target_timestamp_s": args.target_time,
                "default_acceleration_mps2": list(args.default_acceleration),
            }
            metadata.update({
                "prediction_model": model.name,
                "source_timestamp_s": world.timestamp_s,
                "prediction_parameters": prediction_parameters,
            })
            predicted_world = WorldState(
                timestamp_s=args.target_time,
                objects=predicted_objects,
                metadata=metadata,
            )
            print(json.dumps({
                "model": model.name,
                "parameters": prediction_parameters,
                "assumptions": [
                    "Acceleration is constant over the prediction interval.",
                    "Motion remains in each object's source coordinate frame.",
                    "No collisions or external state changes occur during prediction.",
                ],
                "world_state": {
                    "schema_version": 1,
                    **asdict(predicted_world),
                },
            }, indent=2))
            return 0
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "evaluate":
        try:
            from oracle.evaluation import evaluate_positions

            predicted = _load_world_state(args.predictions)
            observed = _load_world_state(args.observations)
            if predicted.timestamp_s != observed.timestamp_s:
                raise ValueError("Prediction and observation snapshots must share a timestamp")
            report = evaluate_positions(predicted.objects, observed.objects)
            print(json.dumps(asdict(report), indent=2))
            return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2


    if args.command == "simulate" and args.simulation_command == "pair":
        try:
            from oracle.dynamics import ConstantAccelerationModel, simulate_sphere_pair

            initial_a = ObjectState(
                object_id="sphere-a",
                label="sphere",
                timestamp_s=0.0,
                position_m=tuple(args.a_position),
                velocity_mps=tuple(args.a_velocity),
            )
            initial_b = ObjectState(
                object_id="sphere-b",
                label="sphere",
                timestamp_s=0.0,
                position_m=tuple(args.b_position),
                velocity_mps=tuple(args.b_velocity),
            )
            result = simulate_sphere_pair(
                initial_a,
                args.a_radius,
                args.a_mass,
                initial_b,
                args.b_radius,
                args.b_mass,
                args.duration,
                args.step,
                restitution=args.restitution,
                model=ConstantAccelerationModel(tuple(args.acceleration)),
            )
            print(json.dumps({
                "model": result.model_name,
                "parameters": {
                    "a_position_m": args.a_position,
                    "a_velocity_mps": args.a_velocity,
                    "a_radius_m": args.a_radius,
                    "a_mass_kg": args.a_mass,
                    "b_position_m": args.b_position,
                    "b_velocity_mps": args.b_velocity,
                    "b_radius_m": args.b_radius,
                    "b_mass_kg": args.b_mass,
                    "acceleration_mps2": args.acceleration,
                    "restitution": args.restitution,
                    "duration_s": args.duration,
                    "step_s": args.step,
                },
                "states_a": [asdict(state) for state in result.states_a],
                "states_b": [asdict(state) for state in result.states_b],
                "contact_events": [asdict(event) for event in result.contact_events],
                "summary": {
                    "sample_count": len(result.states_a),
                    "contact_count": len(result.contact_events),
                    "final_timestamp_s": result.states_a[-1].timestamp_s,
                },
            }, indent=2))
            return 0
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "simulate" and args.simulation_command == "bounce":
        try:
            from oracle.contacts import Plane
            from oracle.dynamics import ConstantAccelerationModel, simulate_sphere_plane
            initial = ObjectState(
                object_id="sphere-1",
                label="sphere",
                timestamp_s=0.0,
                position_m=(0.0, args.height, 0.0),
                velocity_mps=(0.0, args.vertical_velocity, 0.0),
            )
            result = simulate_sphere_plane(
                initial,
                radius_m=args.radius,
                plane=Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                duration_s=args.duration,
                step_s=args.step,
                restitution=args.restitution,
                model=ConstantAccelerationModel((0.0, args.gravity, 0.0)),
            )
            print(json.dumps({
                "model": result.model_name,
                "parameters": {
                    "initial_height_m": args.height,
                    "initial_vertical_velocity_mps": args.vertical_velocity,
                    "gravity_mps2": args.gravity,
                    "sphere_radius_m": args.radius,
                    "restitution": args.restitution,
                    "duration_s": args.duration,
                    "step_s": args.step,
                },
                "states": [asdict(state) for state in result.states],
                "contact_events": [asdict(event) for event in result.contact_events],
                "summary": {
                    "sample_count": len(result.states),
                    "contact_count": len(result.contact_events),
                    "final_timestamp_s": result.states[-1].timestamp_s,
                },
            }, indent=2))
            return 0
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "video" and args.video_command == "track-onnx":
        try:
            from oracle.onnx_yolo import YOLOv8ONNXDetector

            with open(args.classes, encoding="utf-8") as stream:
                class_names = json.load(stream)
            if (
                not isinstance(class_names, list)
                or not all(isinstance(name, str) for name in class_names)
            ):
                raise ValueError("Class names file must contain a JSON array of strings")
            detector = YOLOv8ONNXDetector(
                args.model,
                tuple(class_names),
                input_size=tuple(args.input_size),
                confidence_threshold=args.confidence,
                iou_threshold=args.iou,
            )
            return _stream_video_analysis(
                args.file,
                detector,
                args.stride,
                {
                    "detector": "yolov8-onnx",
                    "model_path": args.model,
                    "class_names": class_names,
                    "input_size": args.input_size,
                    "confidence_threshold": args.confidence,
                    "iou_threshold": args.iou,
                    "stride": args.stride,
                },
            )
        except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "video" and args.video_command == "track-color":
        try:
            from oracle.perception import HSVColorDetector, HSVRange

            detector = HSVColorDetector(
                HSVRange(tuple(args.hsv_lower), tuple(args.hsv_upper)),
                label=args.label,
                min_area_px=args.min_area,
            )
            return _stream_video_analysis(
                args.file,
                detector,
                args.stride,
                {
                    "detector": "hsv-color",
                    "hsv_lower": args.hsv_lower,
                    "hsv_upper": args.hsv_upper,
                    "label": args.label,
                    "min_area_px": args.min_area,
                    "stride": args.stride,
                },
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "video" and args.video_command == "inspect":
        try:
            from oracle.video import inspect_video

            metadata = inspect_video(args.file)
            print(json.dumps(asdict(metadata) | {"duration_s": metadata.duration_s}, indent=2))
            return 0
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
