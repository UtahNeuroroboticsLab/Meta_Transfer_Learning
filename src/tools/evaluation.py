"""Pre-window split checks and paired scoring. No fold generation or training."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Unit:
    participant: str
    recording: str  # canonical dataset + session key
    start: int      # inclusive raw sample
    stop: int       # exclusive raw sample


def validate_fold(experiment, target, eligible, train, validation, test, *,
                  odd_extra=None):
    """Check one declared fold. Inputs are complete units, not derived windows."""
    groups = []
    for name, rows in (("eligible", eligible), ("train", train),
                       ("validation", validation), ("test", test)):
        rows = list(rows)
        if not rows or len(set(rows)) != len(rows):
            raise ValueError(f"Empty or duplicate units in {name}")
        groups.append(set(rows))
    pool, fit, val, holdout = groups
    if fit & val or fit & holdout or val & holdout:
        raise ValueError("A unit crosses partitions")

    previous = None
    for unit in sorted(pool, key=lambda u: (u.recording, u.start)):
        if not unit.recording or not unit.participant or not 0 <= unit.start < unit.stop:
            raise ValueError("Invalid recording identity or sample interval")
        if previous and previous.recording == unit.recording:
            if previous.participant != unit.participant or previous.stop > unit.start:
                raise ValueError("Conflicting ownership or overlapping samples")
        previous = unit

    person = {u for u in pool if u.participant == target}
    expected = person if experiment == "E03" else pool
    if not person or fit | val | holdout != expected:
        raise ValueError("Fold does not cover exactly the eligible cohort")
    if not holdout <= person:
        raise ValueError("Test must contain only the target participant")
    if experiment == "E01":
        if holdout != person:
            raise ValueError("Unseen participant leaked into development")
    elif experiment == "E02":
        if not fit & person or not fit - person:
            raise ValueError("Fit must include target and other participants")
        half, remainder = divmod(len(person), 2)
        if remainder and odd_extra not in ("development", "test"):
            raise ValueError("Declare which half gets the extra unit")
        if len(holdout) != half + (remainder if odd_extra == "test" else 0):
            raise ValueError("Incorrect target half size")
    elif experiment == "E03":
        sessions = {u.recording for u in holdout}
        if len(sessions) != 1 or any(u.recording in sessions for u in fit | val):
            raise ValueError("Hold out exactly one complete session")
    else:
        raise ValueError("Unknown experiment")


def peak_predictions(examples, scores, class_count):
    """One class per trial. Break ties by earliest endpoint, then class index."""
    if examples.keys() != scores.keys():
        raise ValueError("Trial IDs differ from prepared examples")
    predictions = {}
    for trial, contexts in examples.items():
        rows = scores[trial]
        if not contexts or contexts.keys() != rows.keys():
            raise ValueError("Missing or mismatched scoring endpoints")
        values = np.asarray([rows[end] for end in sorted(contexts)], dtype=float)
        if values.shape != (len(contexts), class_count) or not np.isfinite(values).all():
            raise ValueError("Expected finite scores for every mapped gesture")
        predictions[trial] = int(values.argmax() % class_count)
    return predictions


def paired_accuracy(truth, neural, baseline):
    """Mappings keyed by the same predeclared scored example IDs."""
    if not truth or truth.keys() != neural.keys() or truth.keys() != baseline.keys():
        raise ValueError("Both methods must score exactly the nonempty test set")
    return {
        "n": len(truth),
        "neural_accuracy": sum(neural[k] == v for k, v in truth.items()) / len(truth),
        "baseline_accuracy": sum(baseline[k] == v for k, v in truth.items()) / len(truth),
    }
