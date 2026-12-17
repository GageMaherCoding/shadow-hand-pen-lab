"""Regression tests for the trial data that can nominate rewards."""

import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eureka_search import read_run, select_best
from pen_trials import trials


class SelectionInputTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run = Path(scratch.name)
        self.selection_path = self.run / "selection.csv"
        self.rows = [
            {
                "split": "selection",
                "seed": trial.seed,
                "direction": trial.direction,
                "target_angle_deg": trial.angle_deg,
                "initial_error_deg": trial.angle_deg,
                "final_error_deg": 4 if index < 3 else 6,
                "dropped": 0,
                "held_target": int(index < 3),
            }
            for index, trial in enumerate(trials("selection"))
        ]
        (self.run / "progress.csv").write_text(
            "training_steps,held_target,drops,mean_final_error_deg\n"
            "0,0,0,10\n20480,3,0,5\n",
            encoding="utf-8",
        )

    def write_selection(self, rows):
        with self.selection_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def assert_bad_selection(self, rows, expected):
        self.write_selection(rows)
        with self.assertRaisesRegex(ValueError, expected) as raised:
            read_run(self.run)
        self.assertIn(str(self.selection_path), str(raised.exception))
        self.assertIn("train_pen.py evaluate --split selection", str(raised.exception))

    def test_valid_selection_accepts_numeric_reformatting_and_row_reordering(self):
        self.write_selection(self.rows)
        baseline = read_run(self.run)
        reordered = [
            {**row, "seed": f"{row['seed']}.0", "target_angle_deg": int(row["target_angle_deg"])}
            for row in reversed(self.rows)
        ]
        self.write_selection(reordered)
        reformatted = read_run(self.run)
        self.assertEqual(baseline, reformatted)
        self.assertEqual(baseline.count, 16)
        self.assertEqual(baseline.holds, 3)
        self.assertEqual(baseline.drops, 0)

    def test_tied_candidate_keeps_incumbent(self):
        self.write_selection(self.rows)
        incumbent = read_run(self.run)
        challenger = replace(incumbent, path=self.run / "challenger")
        self.assertIs(select_best([challenger], incumbent), incumbent)

    def test_explicit_split_is_required(self):
        rows = [{key: value for key, value in row.items() if key != "split"} for row in self.rows]
        self.assert_bad_selection(rows, "missing columns split")

    def test_renamed_held_out_data_is_rejected(self):
        rows = [{**row, "split": "test"} for row in self.rows]
        self.assert_bad_selection(rows, "'test' row instead of a selection trial")

    def test_missing_trial_is_rejected(self):
        self.assert_bad_selection(self.rows[:-1], "missing selection seeds 3015")

    def test_duplicate_trial_is_rejected(self):
        self.assert_bad_selection([*self.rows[:-1], self.rows[0]], "repeats selection seed 3000")

    def test_seed_from_another_split_is_rejected(self):
        rows = [{**self.rows[0], "seed": 4000}, *self.rows[1:]]
        self.assert_bad_selection(rows, "unexpected selection seed 4000")

    def test_incorrect_angle_or_direction_is_rejected(self):
        for change in ({"direction": "local-y"}, {"target_angle_deg": 12}):
            with self.subTest(change=change):
                rows = [{**self.rows[0], **change}, *self.rows[1:]]
                self.assert_bad_selection(rows, "incorrect trial settings for seed 3000")

    def test_invalid_score_is_rejected(self):
        for change, expected in (
            ({"dropped": 1}, "invalid hold/drop result"),
            ({"held_target": 2}, "invalid hold/drop result"),
            ({"final_error_deg": "nan"}, "non-finite final_error_deg"),
            ({"final_error_deg": 181}, "final angle outside 0–180°"),
        ):
            with self.subTest(change=change):
                rows = [{**self.rows[0], **change}, *self.rows[1:]]
                self.assert_bad_selection(rows, expected)


if __name__ == "__main__":
    unittest.main()
