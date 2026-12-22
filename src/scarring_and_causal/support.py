"""Window eligibility, observed transitions, measurements and positivity."""

import re

import numpy as np
import pandas as pd

from src.harmonization.mortality import death_end
from src.harmonization.panel_builder import COHORTS, N
from src.harmonization.runtime_utils import dump

from . import covariates, measurements, positivity
from .paths import OUT, WORK
from .three_wave_windows import GROUPS, aggregate, make, prepare

IDENTIFIER = re.compile(
    r"^(?:(?:study|participant|personal|subject|person|respondent|patient|household|family|individual|cluster|spouse|partner|survey|record|unique|case)_?id|hh+id(?:pn|c)?|id|pid|pn|idauniq[c]?|mergeid|rahhidnp|radyear|radmonth|dob|date_?of_?birth|birth_?(?:year|month|date|day)|phone_?number|email)$",
    re.I,
)
LINKAGE_FIELDS = set(
    "pid person family hhid hhidpn cluster id mergeid householdid rahhidnp idauniqc respondent_id person_id".split()
)


def check_summary(row):
    """Disallow linkage columns or small unmasked participant counts."""
    for key, value in row.items():
        if IDENTIFIER.match(key) or key.lower() in LINKAGE_FIELDS:
            raise ValueError("Participant column in aggregate summary")
        if key.startswith("n_") and isinstance(value, (float, int, np.number)) and 0 <= value < 10:
            raise ValueError("Small count in aggregate summary")


def run():
    results = {"history": [], "measurements": [], "positivity": []}
    for c in COHORTS:
        v, items, Y, death, panel = prepare(c)
        availability = covariates.prepare(c, v, items, Y)
        scopes = [("W1-9", 9), ("W1-6", 6)] if c == "elsa" else [("full", None)]
        if c == "elsa":
            # Restrict the mortality horizon independently of the interview horizon.
            short = death_end(c, v, 6)[0]
            prior = v.wave.to_numpy() < 6
            assert np.allclose(short[prior], death[0][prior], equal_nan=True)
            assert not np.isfinite(short[~prior]).any()
        for scope, cap in scopes:
            for length in (3, 4):
                w, meta, candidates = make(c, v, death, panel, length, cap)
                rows = [
                    aggregate(
                        c,
                        scope,
                        v,
                        Y,
                        w,
                        length,
                        group,
                        candidates.get(group, meta["n_eligible_before_disjoint"]),
                    )
                    for group in ["All", *GROUPS]
                ]
                assert w.group.isin(GROUPS).all()
                assert meta["n_windows"] == rows[0]["n_windows"]
                assert (w.groupby("pid").w0.diff().dropna() >= length).all()
                results["history"].extend(rows)
                diag = positivity.summarize(c, v, w, scope, length)
                diag.update(covariates.summarize(availability, w))
                assert diag["n_windows"] == diag["n_cov_windows"] == rows[0]["n_windows"]
                if len(w):
                    assert diag["n_windows"] == diag["n_t1_fit"]
                    if length == 4:
                        assert diag["n_t2_fit"] == rows[0]["n_t2_symptoms_valid"]
                results["positivity"].append(diag)
                if length == 3:
                    measures = measurements.audit(c, v, w, include_all=True)
                    assert (
                        len(measures) == len({(r["group"], r["measure"]) for r in measures}) == 20
                    )
                    for row in measures:
                        u = w if row["group"] == "All" else w.loc[w.group.eq(row["group"])]
                        assert N(len(u)) == row["n_windows"] and row["n_t2_death"] == N(
                            u.dead.sum()
                        )
                        row["scope"] = scope
                    results["measurements"].extend(measures)

    for name, rows in results.items():
        for row in rows:
            check_summary(row)
        pd.DataFrame(rows).to_csv(OUT / "tables" / f"window_{name}.csv", index=False)
    dump(WORK / "landmark_support.json", results)
