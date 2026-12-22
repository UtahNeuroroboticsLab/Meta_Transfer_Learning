"""Read the shared protocol without touching participant data."""
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "study_config.json"
REQUIRED = (
    "hypothesis", "data_version", "recording_to_participant", "gesture_mapping",
    "channels", "signal_units", "preprocessing", "windowing", "exclusions",
    "splits", "seed", "methods", "metrics",
)


def _read_config():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("Unsupported study config version")
    protocol = config["protocol"]
    if set(protocol) != set(REQUIRED):
        raise ValueError("Protocol fields differ from the expected schema")
    return config


def recording_registry():
    """Allow data preparation without approving a training protocol."""
    return _read_config()["protocol"]["recording_to_participant"]


def legacy_settings():
    return _read_config()["legacy_goodchannels"]


def load_protocol():
    protocol = _read_config()["protocol"]
    pending = [key for key in REQUIRED if protocol[key] is None]
    if pending:
        raise ValueError("Pending decisions: " + ", ".join(pending))
    return protocol


if __name__ == "__main__":
    try:
        load_protocol()
    except ValueError as error:
        raise SystemExit(str(error))
    print("All fields populated. Scientific review still required.")
