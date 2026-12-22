"""Estimate bidirectional rates, standardized contrasts and tipping mechanisms."""

from pathlib import Path


def _prepare(requires_fit=False):
    from src.config import OUTPUT_DIR, BOOTSTRAP_REPS, SEED, InputError
    from src.harmonization.runtime_utils import load

    for sub in ("draws", "tables", "cache"):
        (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    if requires_fit:
        result = OUTPUT_DIR / "dynamics.json"
        if not result.is_file():
            raise InputError("Run --stage dynamics in this output directory first.")
        config = load(result).get("resampling", {})
        if config != {"seed": SEED, "replicates": BOOTSTRAP_REPS}:
            raise InputError("The seed and bootstrap count must match the fitted dynamics models.")


def run_dynamics():
    """Fit each cohort before pooling estimates and writing aggregate tables."""
    _prepare()
    from src.config import SEED, BOOTSTRAP_REPS, OUTPUT_DIR
    from src.harmonization.runtime_utils import COHORTS, WORK, dump
    from . import ode_engines, adjusted_dynamics, dynamics_estimation, sensitivity
    from . import calibration_validation, grip_validation, synthesis
    from .empirical import observed_recovery

    for c in COHORTS:
        print("Fitting dynamics for", c, flush=True)
        ode_engines.train(c)
        for engine in ("ode", "integral", "ctmc"):
            ode_engines.fitcore(c, engine)
        dynamics_estimation.fit(c)
        sensitivity.run(c)
        adjusted_dynamics.run(c)
        sensitivity.review(c)
        dump(WORK / f"{c}_observed.json", observed_recovery(c))
        dump(WORK / f"{c}_validation.json", calibration_validation.run(c))
        dynamics_estimation.run(c)
    for c in [*COHORTS, "klosa"]:
        dump(WORK / f"{c}_strength.json", grip_validation.run(c))
    results = synthesis.attach_grip(synthesis.build())
    results["resampling"] = dict(seed=SEED, replicates=BOOTSTRAP_REPS)
    calibration_validation.tables({c: x["validation"] for c, x in results["cohorts"].items()})
    dynamics_estimation.tables(results["dynamic"], results["dynamic_meta"])
    grip_validation.tables(results["grip_validation"], results["grip_meta"])
    _write_estimates(results)
    dump(OUTPUT_DIR / "dynamics.json", results)


def _write_estimates(results):
    import pandas as pd
    from src.config import OUTPUT_DIR
    from src.harmonization.runtime_utils import serial

    for name, models in [
        ("functional_dynamics", ["ode", "integral", "ctmc"]),
        ("adjusted_rates", ["adjust_state", "adjust_state_unstrat", "unstrat"]),
        ("outcome_sensitivity", ["badl", "equal", "same_window"]),
        ("observed_recovery", ["empirical"]),
    ]:
        rows = []
        for engine in models:
            for cohort, entry in [*results["cohorts"].items(), ("REML_mHK", results["meta"])]:
                for kind in ("models", "contrasts"):
                    cells = entry.get(engine, {}).get(kind, {})
                    for label, values in cells.items():
                        for metric, item in values.items():
                            item = serial(item)
                            row = dict(
                                engine=engine,
                                cohort=cohort,
                                type=kind,
                                comparison=label,
                                metric=metric,
                            )
                            row.update(
                                {
                                    k: item.get(k)
                                    for k in (
                                        "estimate",
                                        "se",
                                        "p",
                                        "valid",
                                        "valid_fraction",
                                        "above4",
                                        "status",
                                        "k",
                                        "I2",
                                        "tau2",
                                        "scale",
                                    )
                                }
                            )
                            row["lower"], row["upper"] = item.get("ci95") or (None, None)
                            row["PI_lower"], row["PI_upper"] = item.get("prediction") or (
                                None,
                                None,
                            )
                            for method in ("HKSJ", "DL"):
                                alt = item.get(method, {})
                                row[method + "_mean"] = alt.get("estimate")
                                row[method + "_lo"], row[method + "_hi"] = alt.get("ci95") or (
                                    None,
                                    None,
                                )
                                row[method + "_p"] = alt.get("p")
                            rows.append(row)
        pd.DataFrame(rows).to_csv(
            OUTPUT_DIR / "tables" / (name + ".csv"), index=False, encoding="utf-8-sig"
        )


def run_standardization():
    """Reuse the paired household fit and holdout parameters from dynamics."""
    _prepare(requires_fit=True)
    from src.harmonization.runtime_utils import COHORTS, OUT, dump
    from . import marginal_standardization, standardized_years, holdout_projection

    for cohort in COHORTS:
        print("Standardizing", cohort, flush=True)
        marginal_standardization.run(cohort)
        standardized_years.run(cohort)
        holdout_projection.run(cohort)
    result = dict(
        standardized_rates=marginal_standardization.collect(),
        holdout=holdout_projection.collect(),
        years=standardized_years.collect(),
    )
    dump(OUT / "standardization.json", result)


def run_tipping():
    """Refit four mechanistic sensitivity analyses with the same household split."""
    _prepare(requires_fit=True)
    from src.config import manifest, InputError

    if not Path(manifest("tag_path").get("F12656", "")).is_file():
        raise InputError("Specify the HRS skip-tag sidecar in tag_path for F12656.")
    from src.harmonization.runtime_utils import COHORTS, OUT, dump
    from . import tipping_boundaries, extensions, mixed, curves, comparison, tipping_results

    for cohort in COHORTS:
        print("Evaluating tipping mechanisms for", cohort, flush=True)
        tipping_boundaries.run(cohort)
        extensions.run(cohort)
        mixed.run(cohort)
        curves.run(cohort)
        comparison.run(cohort)
    results = tipping_results.prepare()
    tipping_results.tables(results)
    dump(OUT / "tipping.json", results)
