import json
from pathlib import Path


def test_world_state_schema_v1_is_valid_json_and_declares_core_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    schema_path = root / "schemas" / "world-state.v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema_version"]["const"] == 1
    assert schema["properties"]["timestamp_s"]["type"] == "number"
    object_schema = schema["properties"]["objects"]["items"]
    assert set(object_schema["required"]) >= {
        "object_id",
        "label",
        "timestamp_s",
        "position_m",
    }
    assert object_schema["properties"]["position_m"]["minItems"] == 3
    assert object_schema["properties"]["position_m"]["maxItems"] == 3
