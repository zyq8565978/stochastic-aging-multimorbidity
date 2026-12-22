"""Separate household-refitted analyses at every baseline stratum. Aggregate checkpoints only."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.config import BOOTSTRAP_REPS
from src.harmonization.panel_builder import N
from src.harmonization.runtime_utils import dump, error, load

from .counterfactual_ipsi_lmtp import LABELS, SUB, estimate, inputs
from .paths import OUT, WORK
from .treatment_history import CASES, Design, data, specs

DRAWS = OUT / "draws"


def codefile(code, h, spec):
    return f"intervention_{code}_{h}_{spec}"


def savefile(path, seq):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            **{
                k: np.stack(t)
                for k, t in zip(["risk", "diagnostics", "calibration", "censor"], zip(*seq))
            },
        )
    tmp.replace(path)


def fit(job):
    code, h, spec, g = job
    tag = codefile(code, h, spec) + "__" + g
    try:
        v, Y, w = data(code, h)
        baseline = v.f.to_numpy()[w.i1.to_numpy()] >= 0.2
        if g != "all":
            w = w.loc[baseline == (g == "limited")].copy()
        n = len(w)
        people = w.pid.nunique()
        d = inputs(Design(code, h, v, Y, w, spec))
        flags = []
        stages = [d.s] + ([d.t] if d.t else [])
        for stage in stages:
            assert (g == "all") == stage.mixed
            if g != "all":
                assert np.all(stage.strat == (g == "limited"))
            expected = np.column_stack([stage.H, stage.basis(stage.score)])
            assert np.array_equal(expected, stage.U)
            assert all(np.sum(stage.cells == cell) >= 10 for cell in np.unique(stage.cells))
            flags.append(
                dict(
                    design_columns=stage.H.shape[1],
                    integer_support=stage.support,
                    distinct_scores=len(np.unique(stage.score)),
                    explicit_baseline_terms=stage.mixed,
                    score_columns=stage.U.shape[1] - stage.H.shape[1],
                    smooth_quadratic=True,
                    zero_live_coverage_by_wave=[
                        [
                            int(k) + 1
                            for k in np.unique(stage.wave)
                            if not np.any((stage.wave == k) & obs)
                        ]
                        for obs in stage.obs
                    ],
                )
            )
        assert people >= 10 and np.unique(d.cluster).size >= 10
        assert (
            code != "charls"
            or h != 2
            or (set(w.w2) == {3, 4} and flags[0]["zero_live_coverage_by_wave"] == [[]])
        )
        del v, Y, w, expected
        start = time.perf_counter()
        seq = []
        for i in range(BOOTSTRAP_REPS + 1):
            seq.append(estimate(d, i))
            if i % 100 == 0 or i == BOOTSTRAP_REPS:
                print(tag, i, round(time.perf_counter() - start, 2), flush=True)
                savefile(WORK / (tag + ".npz"), seq)
        a = np.stack([t[0] for t in seq])
        assert a.shape[:2] == (BOOTSTRAP_REPS + 1, len(LABELS))
        mass = np.max(abs(a.sum(-1) - 1))
        models = [m for stage in stages for m in stage.models + list(stage.lmodels.values())]
        qa = dict(
            cohort=code,
            horizon=h,
            spec=spec,
            subgroup=g,
            n_windows=N(n),
            n_people=N(people),
            design=flags,
            requested=BOOTSTRAP_REPS,
            completed=BOOTSTRAP_REPS,
            probability_min=a.min(),
            probability_max=a.max(),
            max_mass_error=mass,
            max_gradient=max(m.worst for m in models),
            iterations=max(m.maxit for m in models),
            logit_runs=sum(m.calls for m in models),
            outcomes=d.outcomes,
            point_in_bounds=bool(a[0].min() >= 0 and a[0].max() <= 1),
            all_in_bounds=bool(a.min() >= 0 and a.max() <= 1),
        )
        assert mass < 1e-12 and np.isfinite(a).all()
        dump(WORK / (tag + ".json"), qa)
        print(tag, "finished", qa["all_in_bounds"], flush=True)
        return True
    except BaseException as exc:
        print(tag, "failed", flush=True)
        error(exc)
        return False


def jobs():
    return [(c, h, s) for s in ("main", "lag", "behavior") for c, h in CASES if s in specs(c)]


def parts():
    # Scatter the more expensive two-decision blocks first.
    scores = {
        "hrs": 1.0,
        "share": 0.97,
        "elsa": 0.15,
        "elsa9": 0.31,
        "mhas": 0.13,
        "charls": 0.18,
        "charls_w5": 0.21,
    }
    tasks = [(*job, g) for job in jobs() for g in SUB]

    def cost(job):
        c, h, s, g = job
        return (
            scores[c]
            * (2.2 if h == 4 else 1.0)
            * {"all": 1.0, "independent": 0.58, "limited": 0.40}[g]
            * {"main": 1.0, "lag": 0.89, "behavior": 1.13}[s]
        )

    return sorted(tasks, key=cost, reverse=True)


def collect():
    DRAWS.mkdir(exist_ok=True)
    for job in jobs():
        tag = codefile(*job)
        qa = {}
        arr = []
        for g in SUB:
            path = tag + "__" + g
            qa[g] = load(WORK / (path + ".json"))
            assert qa[g]["subgroup"] == g and qa[g]["completed"] == BOOTSTRAP_REPS
            with np.load(WORK / (path + ".npz"), allow_pickle=False) as a:
                arr.append({k: a[k] for k in a.files})
        assert qa["all"]["n_windows"] == qa["independent"]["n_windows"] + qa["limited"]["n_windows"]
        q = qa["all"].copy()
        q.pop("subgroup")
        for k in ("max_mass_error", "probability_max", "iterations", "max_gradient"):
            q[k] = max(t[k] for t in qa.values())
        for k in ("point_in_bounds", "all_in_bounds"):
            q[k] = all(t[k] for t in qa.values())
        q["probability_min"] = min(t["probability_min"] for t in qa.values())
        q["logit_runs"] = sum(t["logit_runs"] for t in qa.values())
        q["by_stratum"] = qa
        packed = {k: np.stack([t[k] for t in arr], axis=1) for k in arr[0]}
        assert all(
            t.shape[:2] == (BOOTSTRAP_REPS + 1, 3) and np.isfinite(t).all() for t in packed.values()
        )
        np.savez_compressed(DRAWS / (tag + ".npz"), **packed)
        dump(WORK / (tag + ".json"), q)


def run(workers=8):
    todo = parts()
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            ready = list(pool.map(fit, todo))
        if not all(ready):
            raise ArithmeticError()
    collect()
