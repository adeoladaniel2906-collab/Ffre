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
