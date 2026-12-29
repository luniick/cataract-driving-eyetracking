import numpy as np
import pandas as pd
import pytest

from cataract_eyetracking.stats import (
    cell_summary,
    complete_participants,
    mixed_model,
    mixed_model_terms,
    paired_tests,
    participant_means,
    rm_anova,
)


def _samples(n_participants=12, samples_per_cell=200, night_effect=0.5, severity_effect=0.0, seed=0):
    """Many samples per participant and cell; participants differ a lot from each other."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        offset = rng.normal(0, 2.0)
        for severity in (0.0, 26.6, 53.3, 80.0):
            for condition in (0, 1):
                mean = offset + night_effect * (condition == 0) + severity_effect * severity / 80
                values = mean + rng.normal(0, 1.0, samples_per_cell)
                rows.append(pd.DataFrame({"PID": p, "Severity": severity, "Condition": condition, "value": values}))
    return pd.concat(rows, ignore_index=True)


def test_participant_means_reduce_to_one_row_per_cell():
    cells = participant_means(_samples(), "value")
    assert len(cells) == 12 * 8
    assert (cells["n"] == 200).all()


def test_rm_anova_uses_participants_not_samples():
    cells = participant_means(_samples(night_effect=0.6), "value")
    table, dropped = rm_anova(cells, "value")
    assert dropped == []
    assert table.loc["Condition", "Den DF"] == 11  # 12 participants - 1, not thousands of samples
    assert table.loc["Condition", "Pr > F"] < 0.01
    assert table.loc["Severity", "Pr > F"] > 0.01


def test_no_effect_is_not_significant_after_aggregation():
    """With no true effect, sample-level tests often look significant; per-participant tests should not."""
    cells = participant_means(_samples(night_effect=0.0, seed=5), "value")
    table, _ = rm_anova(cells, "value")
    assert (table["Pr > F"] > 0.01).all()


def test_complete_participants_drops_people_with_missing_cells():
    cells = participant_means(_samples(n_participants=4), "value")
    cells = cells.drop(index=cells.index[0])
    kept, dropped = complete_participants(cells, "value")
    assert dropped == [0]
    assert kept["PID"].nunique() == 3


def test_mixed_model_keeps_incomplete_participants_and_finds_effect():
    cells = participant_means(_samples(night_effect=0.6), "value")
    cells = cells.drop(index=cells.index[:3])
    result = mixed_model(cells, "value")
    assert result.model.n_groups == 12
    terms = mixed_model_terms(result)
    condition_row = [i for i in terms.index if i.startswith("C(Condition)") and ":" not in i][0]
    assert terms.loc[condition_row, "pvalue"] < 0.01


def test_paired_tests_with_holm_correction():
    cells = participant_means(_samples(night_effect=0.8), "value")
    result = paired_tests(cells, "value", compare="Condition", within="Severity")
    assert len(result) == 4
    assert (result["n"] == 12).all()
    assert (result["p_holm"] >= result["p"]).all()
    assert (result["mean_diff"] < 0).all()  # level_b = daylight (1) is lower than night (0)


def test_cell_summary_counts_participants():
    cells = participant_means(_samples(n_participants=5), "value")
    summary = cell_summary(cells, "value")
    assert len(summary) == 8 and (summary["participants"] == 5).all()
    assert summary["se"].notna().all()
