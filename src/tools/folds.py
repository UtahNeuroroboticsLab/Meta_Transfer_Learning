"""Reproduce the predeclared whole-session plan without reading signals."""
from random import Random


def aliases(protocol):
    """Index the full registry, including absent sessions, before filtering."""
    registry = protocol["recording_to_participant"]
    people = sorted({entry["participant_id"] for entry in registry.values()})
    owners = {p: f"P{i:02}" for i, p in enumerate(people, 1)}
    recordings = {}
    for person in people:
        keys = sorted(f"{dataset}_{s}" for dataset, entry in registry.items()
                      if entry["participant_id"] == person for s in entry["session_ids"])
        for index, key in enumerate(keys, 1):
            recordings[key] = f"{owners[person]}S{index:02}"
    return owners, recordings


def generate_assignments(protocol, available):
    """Draw targets once. Reserve tests before taking validation from development."""
    cfg = protocol["splits"]
    if (not isinstance(protocol["seed"], int) or cfg["half_split_unit"] != "session"
            or cfg["odd_extra"] != "development"
            or cfg["target_selection"] != "seeded_without_replacement_shared_across_experiments"
            or cfg["validation"]["source"] != "training_portion"
            or cfg["validation"]["selection"] != {
                "E01": "one_other_participant", "E02": "one_target_development_session",
                "E03": "one_other_target_session"}):
        raise ValueError("Unsupported session split protocol")
    owners, codes = aliases(protocol)
    available = list(available)
    if len(set(available)) != len(available) or not set(available) <= codes.keys():
        raise ValueError("Duplicate or unregistered session")
    pool = {codes[k] for k in available}
    groups = {p: sorted(k for k in pool if k.startswith(p + "S")) for p in owners.values()}
    if any(len(v) < 3 for v in groups.values()):
        raise ValueError("Insufficient sessions for the declared cohort")
    rng = Random(protocol["seed"])
    plans = {k: [] for k in cfg["validation"]["selection"]}
    for target in rng.sample(sorted(groups), cfg["folds_per_experiment"]):
        own = groups[target]
        other = rng.choice(sorted(set(groups) - {target}))
        shuffled = rng.sample(own, len(own))
        half = len(own) // 2
        test, val = rng.sample(own, 2)
        for design, cohort, held, validation in (
                ("E01", pool, own, groups[other]),
                ("E02", pool, shuffled[:half], [shuffled[half]]),
                ("E03", set(own), [test], [val])):
            plans[design].append(dict(target=target, train=sorted(cohort-set(held)-set(validation)),
                                      validation=sorted(validation), test=sorted(held)))
    return plans
