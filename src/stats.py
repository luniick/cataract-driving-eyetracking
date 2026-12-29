"""Repeated-measures statistics.

Every participant drove every severity x condition combination, so the observations are not
independent. The data are therefore first reduced to one value per participant and cell, and then
tested with a repeated-measures ANOVA and a linear mixed model (random intercept per participant).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests

SUBJECT = "PID"
FACTORS = ["Severity", "Condition"]


def participant_means(
    data: pd.DataFrame, value: str, subject: str = SUBJECT, factors: list[str] = FACTORS, agg: str = "mean"
) -> pd.DataFrame:
    """One row per participant and cell, with the aggregated value and the number of rows behind it."""
    grouped = data.dropna(subset=[value]).groupby([subject, *factors])[value]
    out = grouped.agg(agg).rename(value).to_frame()
    out["n"] = grouped.size()
    return out.reset_index()


def complete_participants(
    cells: pd.DataFrame, value: str, subject: str = SUBJECT, factors: list[str] = FACTORS
) -> tuple[pd.DataFrame, list]:
    """Keep participants with a value in every cell (needed for the repeated-measures ANOVA)."""
    n_cells = int(np.prod([cells[f].nunique() for f in factors]))
    counts = cells.dropna(subset=[value]).groupby(subject).size()
    complete = counts[counts == n_cells].index
    dropped = sorted(set(cells[subject]) - set(complete), key=str)
    return cells[cells[subject].isin(complete)].copy(), dropped


def rm_anova(
    cells: pd.DataFrame, value: str, subject: str = SUBJECT, factors: list[str] = FACTORS
) -> tuple[pd.DataFrame, list]:
    """Two-way repeated-measures ANOVA. Returns the ANOVA table and the participants left out."""
    complete, dropped = complete_participants(cells, value, subject, factors)
    table = AnovaRM(complete, depvar=value, subject=subject, within=factors).fit().anova_table
    return table, dropped


def mixed_model(cells: pd.DataFrame, value: str, subject: str = SUBJECT, factors: list[str] = FACTORS):
    """Linear mixed model ``value ~ C(Severity) * C(Condition)`` with a random intercept per participant.
    Unlike the RM-ANOVA it keeps participants with a missing cell."""
    formula = f"{value} ~ " + " * ".join(f"C({f})" for f in factors)
    data = cells.dropna(subset=[value])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.mixedlm(formula, data, groups=data[subject]).fit(reml=True)


def mixed_model_terms(result) -> pd.DataFrame:
    """Joint Wald tests per model term (main effects and interaction)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wald = result.wald_test_terms(skip_single=False, scalar=True)
    table = wald.table if hasattr(wald, "table") else wald.summary_frame()
    return table.drop(index=[i for i in table.index if i in ("Intercept", "Group Var")], errors="ignore")


def paired_tests(
    cells: pd.DataFrame,
    value: str,
    compare: str,
    within: str | None = None,
    subject: str = SUBJECT,
    method: str = "wilcoxon",
) -> pd.DataFrame:
    """Pairwise paired tests between the levels of ``compare`` (optionally separately for each level
    of ``within``), Holm-corrected within each family.

    Example: day vs night at every severity -> ``compare="Condition", within="Severity"``.
    """
    rows = []
    blocks = cells.groupby(within) if within else [(None, cells)]
    for block, part in blocks:
        wide = part.pivot_table(index=subject, columns=compare, values=value)
        levels = list(wide.columns)
        family = []
        for a_i, a in enumerate(levels):
            for b in levels[a_i + 1 :]:
                pair = wide[[a, b]].dropna()
                diff = pair[b] - pair[a]
                if len(pair) < 2 or np.allclose(diff, 0):
                    stat, p = np.nan, np.nan
                elif method == "wilcoxon":
                    stat, p = stats.wilcoxon(pair[a], pair[b])
                else:
                    stat, p = stats.ttest_rel(pair[a], pair[b])
                family.append({
                    within or "block": block, "level_a": a, "level_b": b, "n": len(pair),
                    "mean_diff": diff.mean(), "statistic": stat, "p": p,
                })
        ps = np.array([r["p"] for r in family], dtype=float)
        ok = np.isfinite(ps)
        adjusted = np.full_like(ps, np.nan)
        if ok.any():
            adjusted[ok] = multipletests(ps[ok], method="holm")[1]
        for r, p_adj in zip(family, adjusted):
            r["p_holm"] = p_adj
            rows.append(r)
    return pd.DataFrame(rows)


def cell_summary(cells: pd.DataFrame, value: str, factors: list[str] = FACTORS) -> pd.DataFrame:
    """Mean, standard error and number of participants per cell (computed over participant values)."""
    g = cells.groupby(factors)[value]
    return pd.DataFrame({"mean": g.mean(), "se": g.sem(), "participants": g.count()}).reset_index()
