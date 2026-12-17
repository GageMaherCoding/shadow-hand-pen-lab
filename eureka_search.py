"""Select reward candidates and prepare Eureka-style feedback for a revision.

Adapted from Eureka (Copyright (c) 2023 Eureka Team), under the MIT License.
See LICENSE-Eureka.txt for the original notice. The port retains the per-round
argmax, strict incumbent update, and sampled metric summaries from eureka.py.
Local CSVs replace Isaac Gym TensorBoard, and the fitness is a tuple of
independent pen-turn metrics. The report is read by the reward author.
"""

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path

from pen_trials import Trial, trials


EUREKA_REVISION = "9eee42808b52d8abc14845d1547bfde886403ccc"
EUREKA_SOURCE = f"https://github.com/eureka-research/Eureka/blob/{EUREKA_REVISION}/eureka/eureka.py"
RESULT_FIELDS = ("held_target", "dropped", "final_error_deg")
TRIAL_FIELDS = ("split", "seed", "direction", "target_angle_deg")
PROGRESS_METRICS = ("held_target", "drops", "mean_final_error_deg")


@dataclass(frozen=True)
class SelectionResult:
    trial: Trial
    held: int
    dropped: int
    final_error: float


@dataclass(frozen=True)
class Run:
    path: Path
    holds: int
    drops: int
    mean_error: float
    count: int
    trial_keys: tuple[Trial, ...]
    progress: dict[str, list[float]]
    by_angle: dict[float, tuple[int, int, float]]

    @property
    def score(self):
        return self.holds, -self.drops, -self.mean_error


def read_rows(path, required):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if missing := set(required) - set(reader.fieldnames or []):
            raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no trial or checkpoint rows")
    return rows


def number(row, key, path):
    try:
        value = float(row[key])
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path} has an invalid {key} value {row[key]!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"{path} has a non-finite {key} value")
    return value


def read_selection(path):
    expected = {trial.seed: trial for trial in trials("selection")}
    selected = {}
    for row in read_rows(path, (*TRIAL_FIELDS, *RESULT_FIELDS)):
        if row["split"] != "selection":
            raise ValueError(f"{path} contains a {row['split']!r} row instead of a selection trial")
        seed = number(row, "seed", path)
        if seed not in expected:
            raise ValueError(f"{path} has unexpected selection seed {seed:g}")
        trial = expected[seed]
        if trial.seed in selected:
            raise ValueError(f"{path} repeats selection seed {trial.seed}")
        if row["direction"] != trial.direction or number(row, "target_angle_deg", path) != trial.angle_deg:
            raise ValueError(
                f"{path} lists incorrect trial settings for seed {trial.seed}. "
                f"Expected {trial.angle_deg:g}° in direction {trial.direction}"
            )
        held = number(row, "held_target", path)
        dropped = number(row, "dropped", path)
        error = number(row, "final_error_deg", path)
        if held not in (0, 1) or dropped not in (0, 1) or held + dropped > 1:
            raise ValueError(f"{path} has an invalid hold/drop result for selection seed {trial.seed}")
        if not 0 <= error <= 180:
            raise ValueError(f"{path} has a final angle outside 0–180° for selection seed {trial.seed}")
        selected[trial.seed] = SelectionResult(trial, int(held), int(dropped), error)

    if missing := expected.keys() - selected.keys():
        raise ValueError(f"{path} is missing selection seeds {', '.join(map(str, sorted(missing)))}")
    return [selected[seed] for seed in expected]


def read_run(path):
    path = Path(path)
    selection_path = path / "selection.csv"
    try:
        selected = read_selection(selection_path)
    except (ValueError, OSError) as error:
        raise ValueError(
            f"{error}. Regenerate the file for this policy with "
            "`train_pen.py evaluate --split selection`."
        ) from error

    angle_results = {}
    for result in selected:
        angle_results.setdefault(result.trial.angle_deg, []).append((result.held, result.final_error))
    by_angle = {
        angle: (int(sum(held for held, _ in results)), len(results),
                sum(error for _, error in results) / len(results))
        for angle, results in angle_results.items()
    }

    progress_path = path / "progress.csv"
    checkpoints = read_rows(progress_path, ("training_steps", *PROGRESS_METRICS))
    terms = [key for key in checkpoints[0] if key and key.startswith("reward_")]
    progress = {
        key: [number(row, key, progress_path) for row in checkpoints if row[key] not in (None, "")]
        for key in ("training_steps", *PROGRESS_METRICS, *terms)
    }
    return Run(
        path=path,
        holds=sum(result.held for result in selected),
        drops=sum(result.dropped for result in selected),
        mean_error=sum(result.final_error for result in selected) / len(selected),
        count=len(selected),
        trial_keys=tuple(result.trial for result in selected),
        progress=progress,
        by_angle=by_angle,
    )


def select_best(candidates, incumbent=None):
    """Choose the round winner and retain the incumbent unless it is beaten."""
    if not candidates:
        raise ValueError("Provide at least one candidate")
    reference = candidates[0]
    for run in [*candidates[1:], *([incumbent] if incumbent is not None else [])]:
        if run.count != reference.count or run.trial_keys != reference.trial_keys:
            raise ValueError(f"{run.path} and {reference.path} have different selection trials")

    # Eureka eureka.py:288–300 uses argmax over successes and retains the
    # best overall only on strict improvement. Here the key prioritizes held
    # targets, then fewer drops, then smaller final pen-axis error.
    winner = max(candidates, key=lambda run: run.score)
    if incumbent is None or winner.score > incumbent.score:
        return winner
    return incumbent


def reflection(run):
    lines = [f"### Feedback for `{run.path.name}`", ""]
    if (recipe := run.path / "reward.json").is_file():
        lines.extend(("```json", recipe.read_text(encoding="utf-8").strip(), "```", ""))
    if run.by_angle:
        lines.extend((
            "Selection trials by target angle.", "",
            "| Target angle | Targets held | Mean final error |",
            "| ---: | ---: | ---: |",
        ))
        for angle, (holds, count, mean_error) in sorted(run.by_angle.items()):
            lines.append(f"| {angle:g}° | {holds}/{count} | {mean_error:.3f}° |")
        lines.append("")
    lines.append("Checkpoint metric samples with maximum, mean, and minimum over the full trace.")
    lines.append("")
    # Port of the reporting loop in Eureka eureka.py:237–267. The stride
    # samples the learning curve; the extrema and mean use the full series.
    epoch_freq = max(len(run.progress["training_steps"]) // 10, 1)
    for metric, series in run.progress.items():
        if metric == "training_steps" or not series:
            continue
        digits = 4 if metric.startswith("reward_") else 2
        samples = ", ".join(f"{value:.{digits}f}" for value in series[::epoch_freq])
        lines.append(
            f"- `{metric}` [{samples}]. Maximum {max(series):.{digits}f}, "
            f"mean {sum(series) / len(series):.{digits}f}, minimum {min(series):.{digits}f}."
        )
    return "\n".join(lines)


def report(candidates, incumbent=None):
    round_best = select_best(candidates)
    best = select_best(candidates, incumbent)
    lines = [
        "# Eureka reward reflection",
        "",
        f"Round winner is `{round_best.path.name}`. Retained best is `{best.path.name}`.",
        "",
        "Candidates are ranked by most held targets, then fewest drops, then lowest mean final error.",
        "",
        "| Candidate | Targets held | Drops | Mean final error |",
        "| --- | ---: | ---: | ---: |",
    ]
    for run in [*candidates, *([incumbent] if incumbent is not None else [])]:
        lines.append(f"| `{run.path.name}` | {run.holds}/{run.count} | {run.drops} | {run.mean_error:.3f}° |")
    lines.extend((
        "", reflection(round_best), "",
        "Use the task results and individual reward terms to propose a revised recipe.", "",
        f"[Eureka metric summaries]({EUREKA_SOURCE}#L237-L267) · "
        f"[Eureka winner selection]({EUREKA_SOURCE}#L288-L300)", "",
    ))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--incumbent", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    try:
        candidates = [read_run(path) for path in args.runs]
        incumbent = read_run(args.incumbent) if args.incumbent else None
        result = report(candidates, incumbent)
        if args.out:
            args.out.write_text(result, encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(result, end="")


if __name__ == "__main__":
    main()
