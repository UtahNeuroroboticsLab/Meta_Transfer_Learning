# Meta Transfer Learning

Can a small adapter translate Utah EMG into a signal that preserves EMG properties and lets a frozen Meta decoder generalize to new people?

This branch starts with the study protocol only. No experiments are approved or running here. Earlier implementations remain on main.

- [Study settings](study_config.json) are the only source of method parameters. null means undecided, not a default.
- [Working rules](AGENTS.md) govern changes and verification. [Current task](ACTIVE_TASK.md) records scope and open decisions.
- Run `python src/tools/study.py` from the repo root to list pending decisions. This reads no study data and does not train anything.

Keep shared functions in src/tools and add workflows in src/analysis only when needed. Keep raw data and weights outside Git. Track code, protocols and approved de-identified summaries on GitHub. Use commit history for earlier versions.
