"""One orchestration path for all three designs. Explicit inputs required for fitting."""
import argparse
import hashlib
import json
import subprocess

from src.tools.evaluation import paired_accuracy, peak_predictions, validate_fold
from src.tools.folds import aliases, generate_assignments
from src.tools.results import DESIGNS, plot_report, report_path, save_report, summarize
from src.tools.study import CONFIG, load_protocol


def checked_plan(protocol, units):
    """Resolve opaque split IDs against the independently prepared eligible pool."""
    splits = protocol["splits"]
    if splits["validation"]["source"] != "training_portion":
        raise ValueError("Validation must come from the training portion")
    count = splits["folds_per_experiment"]
    assignments = splits["assignments"]
    if set(assignments) != set(DESIGNS) or count < 2:
        raise ValueError("Expected all three designs and multiple folds")
    owners = {f"{dataset}_{session}": entry["participant_id"]
              for dataset, entry in protocol["recording_to_participant"].items()
              for session in entry["session_ids"]}
    for u in units.values():
        if owners.get(u.recording) != u.participant:
            raise ValueError("Unknown recording or wrong owner")
    if assignments != generate_assignments(protocol, (u.recording for u in units.values())):
        raise ValueError("Declared folds differ from seeded plan or session inventory")
    people, codes = aliases(protocol)
    participants = {alias: person for person, alias in people.items()}
    by_code = {codes[u.recording]: u for u in units.values()}
    plan = []
    targets = None
    for design in DESIGNS:
        folds = assignments[design]
        current = [f["target"] for f in folds]
        if len(current) != count or len(set(current)) != count or (
                targets is not None and targets != current):
            raise ValueError("Expected the same distinct targets in the same order")
        targets = current
        for number, fold in enumerate(folds, 1):
            parts = {k: tuple(by_code[i] for i in fold[k]) for k in ("train", "validation", "test")}
            validate_fold(design, participants[fold["target"]], units.values(), **parts,
                          odd_extra=splits["odd_extra"])
            plan.append((design, number, fold, parts))
    return plan


def run_paired(name, units, prepare, *, checkpoint, reference, device):
    """Run the configured methods only after the full protocol gate passes."""
    from functools import partial
    from src.tools import backends

    adapter = partial(backends.neural, checkpoint=checkpoint, reference=reference, device=device)
    return run(name, units, prepare, adapter, backends.baseline, baseline_name="LinearSVC")


def run(name, units, prepare, neural, baseline, *, baseline_name="Linear SVM"):
    """Prepare once per fold. Model callbacks receive no test truth."""
    protocol = load_protocol()
    if (protocol["metrics"]["unit"] != "trial" or
            protocol["metrics"]["within_trial"] != "peak_score"):
        raise ValueError("Expected trial accuracy with peak scoring")
    plan = checked_plan(protocol, units)
    if report_path(name).exists():
        raise FileExistsError(name)
    if protocol["metrics"]["aggregation"] != "unweighted_fold_mean_and_sample_sd":
        raise ValueError("Unsupported aggregation")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=CONFIG.parent):
        raise ValueError("Commit changes first for reproducible provenance")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=CONFIG.parent, text=True).strip()
    digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    rows = []
    for design, number, fold, parts in plan:
        fit, validation, examples, truth = prepare(parts, protocol)
        if not truth or examples.keys() != truth.keys():
            raise ValueError("Test input IDs differ from expected scores")
        # Each callback fits on development data and returns a prediction function.
        classes = len(protocol["gesture_mapping"])
        nn = peak_predictions(examples, neural(fit, validation, protocol)(examples), classes)
        svm = peak_predictions(examples, baseline(fit, validation, protocol)(examples), classes)
        scores = paired_accuracy(truth, nn, svm)
        for metric in ("neural_accuracy", "baseline_accuracy"):
            scores[metric] = float(scores[metric])
        rows.append({"experiment": design, "fold": number, "target": fold["target"],
                     "split_ids": {k: fold[k] for k in parts}, **scores})
    count = protocol["splits"]["folds_per_experiment"]
    return save_report(name, {
        "schema_version": 1, "baseline_name": baseline_name, "commit": revision, "config_sha256": digest,
        "data_version": protocol["data_version"], "seed": protocol["seed"],
        "exclusions": protocol["exclusions"], "unit": protocol["metrics"]["unit"],
        "folds_per_experiment": count, "folds": rows, "summary": summarize(rows, count),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="RUN_ID", help="View an existing local report")
    args = parser.parse_args()
    if args.plot:
        import matplotlib.pyplot as plt
        plot_report(json.loads(report_path(args.plot).read_text(encoding="utf-8")))
        plt.show()
    else:
        try:
            load_protocol()
        except ValueError as error:
            parser.error(str(error))
        print("Protocol populated. No training started; scientific review still required.")


if __name__ == "__main__":
    main()
