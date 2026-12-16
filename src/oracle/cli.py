"""Command-line entry point for ORACLE."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from oracle import __version__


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
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "doctor":
        print(json.dumps({"status": "ok", "version": __version__, "core": "available"}, indent=2))
        return 0

    if args.command == "inspect":
        try:
            with open(args.file, encoding="utf-8") as stream:
                document = json.load(stream)
            if not isinstance(document, dict):
                raise TypeError("Top-level JSON value must be an object")
            required = {"timestamp_s", "objects"}
            missing = required.difference(document)
            if missing:
                raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")
            if not isinstance(document["objects"], list):
                raise TypeError("'objects' must be a JSON array")
            print(json.dumps({
                "status": "parsed",
                "timestamp_s": document["timestamp_s"],
                "object_count": len(document["objects"]),
            }, indent=2))
            return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"oracle: {exc}", file=sys.stderr)
            return 2

    if args.command == "video" and args.video_command == "track-color":
        try:
            from oracle.perception import HSVColorDetector, HSVRange
            from oracle.pipeline import analyze_video

            detector = HSVColorDetector(
                HSVRange(tuple(args.hsv_lower), tuple(args.hsv_upper)),
                label=args.label,
                min_area_px=args.min_area,
            )
            frame_count = 0
            detection_count = 0
            track_ids: set[str] = set()
            for result in analyze_video(args.file, detector, stride=args.stride):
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
                }
            }))
            return 0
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
