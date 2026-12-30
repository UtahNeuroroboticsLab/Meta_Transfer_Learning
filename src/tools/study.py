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


def gesture_mapping():
    return _read_config()["protocol"]["gesture_mapping"]


def meta_output_ids():
    """Shared decoder and teacher column order, indexed by Utah KDF class."""
    return [row["output"] for row in gesture_mapping()]


def neural_settings():
    """Architecture and objective for synthetic checks, not training approval."""
    return _read_config()["protocol"]["methods"]["neural"]


def recording_registry():
    """Allow data preparation without approving a training protocol."""
    return _read_config()["protocol"]["recording_to_participant"]


def window_settings():
    """Allow synthetic checks while the full training protocol remains locked."""
    protocol = _read_config()["protocol"]
    return protocol["windowing"], protocol["methods"]["baseline"]["features"]


def model_signal_settings():
    """Share acquisition and verified filter parameters, not detector outputs."""
    config = _read_config()
    protocol = config["protocol"]
    native = config["legacy_goodchannels"]
    if protocol["channels"] != "legacy_goodchannels.retained_channels":
        raise ValueError("Unknown Utah channel selection")
    return {
        **{k: native[k] for k in ("fs", "input_channels", "filter_order",
                                 "notch_hz", "highpass_hz", "retained_channels")},
        **protocol["preprocessing"],
        "context_ms": protocol["windowing"]["context_ms"],
        "units": protocol["signal_units"],
        "sample_rate_hz": protocol["windowing"]["sample_rate_hz"],
    }


def legacy_settings():
    return _read_config()["legacy_goodchannels"]


def _pending(value, path):
    if path == "protocol.exclusions" and value == []:
        return  # Explicitly reviewed: no exclusions. None still means pending.
    if value is None or value == {} or value == []:
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _pending(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _pending(item, f"{path}[{index}]")


def load_protocol():
    protocol = _read_config()["protocol"]
    pending = list(_pending(protocol, "protocol"))
    if pending:
        raise ValueError("Pending decisions: " + ", ".join(pending))
    return protocol


if __name__ == "__main__":
    try:
        load_protocol()
    except ValueError as error:
        raise SystemExit(str(error))
    print("All fields populated. Scientific review still required.")
