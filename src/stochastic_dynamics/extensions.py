"""Extended indices: train-defined coverage, primary split and paired household ODE refits.
Only the reference paper anchors may contain diagnoses. All additional items come from core.
"""

from src.config import BOOTSTRAP_REPS, manifest


import numpy as np
import pandas as pd
from src.harmonization.cohort_setup import CORE, DX, setup
from src.harmonization.runtime_utils import Intervals, N, WORK, dump
from src.stochastic_dynamics.ode_engines import DRAWS, one
from src.harmonization.vital_mortality import _get, _key, ROOT, MAIN
from src.stochastic_dynamics import anchor
import pyarrow.parquet as pq

RESERVE = ["S0_clean", "G1", "PP_2+"]
BI = "walkra lifta walk100a pusha sita clim1a".split()
CAN = BI + ["hearing", "sight", "painlv", "shlt", "abnormal_bmi"]
FILL = ["walk1kma", "housewka"]


def groups(d, kind, train=False):
    state = d.state_train if train else d.state
    g = {}
    if kind in ("full", "ext"):
        g["overall"] = pd.Series(True, index=d.index)
    if kind == "ext":
        g.update({s: state.eq(s) for s in CORE})
    if kind in ("func", "ext"):
        for s in RESERVE:
            g[s + "_MH"] = state.eq(s) & d.edu.isin([2, 3])
            g[s + "_L"] = state.eq(s) & d.edu.eq(1)
    return g


def extended(c, v, I, Y):
    source = ROOT / "core" / f"{c}.parquet"
    key = MAIN[c][1]
    fields = {s.lower() for s in pq.ParquetFile(source).schema_arrow.names}
    spec = {s: [s] for s in CAN + FILL}
    spec["abnormal_bmi"] = ["bmi" if "bmi" in fields else "mbmi"]
    if c in ["hrs", "mhas"]:
        spec["walk100a"] = ["walk1a"]
    if c == "charls":
        spec.update(shlt=["srh"], hearing=["hear"], sight=["eyesight_distance", "eyesight_close"])
    if c == "share":
        spec["sight"] = ["dsight", "nsight"]
    cols = [s for var in CAN + FILL for s in spec[var] if s in fields]
    assert len(cols) == len(set(cols)) and not set(cols).intersection(I)
    assert not set(cols).intersection(
        DX + ["respe", "cesd", "cesd10", "cesd_m", "eurod", "imrc", "dlrc", "imrc8", "dlrc8"]
    )
    x = _get(source, [key, "wave", *cols])
    idx = pd.MultiIndex.from_arrays([_key(v.person, c), v.wave])
    x.index = pd.MultiIndex.from_arrays([_key(x[key.lower()], c), x.wave])
    assert idx.is_unique and x.index.is_unique and len(x) == len(v) and idx.isin(x.index).all()
    x = x[cols].reindex(idx).astype(float)
    test = v.test.to_numpy()

    def coverage(y):
        ok = np.isfinite(y)

        def show(a):
            return float(a.mean()) if min(a.sum(), (~a).sum()) >= 10 else None

        return dict(train=show(ok[~test]), test=show(ok[test]), all=show(ok))

    records = [
        dict(
            item=i,
            fields=[i],
            rule="Binary, 1 denotes difficulty",
            include=True,
            reason="base",
            **coverage(y),
        )
        for i, y in zip(I, Y.T)
    ]
    vectors = [Y]
    selected = []
    for a in CAN + FILL:
        names = spec[a]
        extra = a in FILL
        if not set(names) <= fields:
            if not extra:
                records.append(
                    dict(
                        item=a,
                        fields=[],
                        include=False,
                        rule="—",
                        reason="absent",
                        train=None,
                        test=None,
                        all=None,
                    )
                )
            continue
        z = x[names].to_numpy()
        q = z[:, 0]
        if a in BI + FILL:
            y = np.where(np.isin(q, [0.0, 1.0]), q, np.nan)
            rule = "Binary, 1 denotes difficulty"
        elif a == "abnormal_bmi":
            y = np.where(np.isfinite(q) & (q > 0), (q < 18.5) | (q >= 30), np.nan)
            rule = "Positive BMI below 18.5 or at least 30 kg/m2"
        elif a == "painlv":
            y = np.where(np.isin(q, [0, 1, 2, 3]), q >= 2, np.nan)
            rule = "At least 2 on a 0 to 3 scale"
        elif c == "elsa" and a == "shlt":
            # Direct field agreement check with F09004 raw shlt for every observed wave.
            assert not np.isfinite(q[v.wave.to_numpy() == 3]).any()
            y = np.where(
                np.isin(q, [1, 2, 3, 4, 5]),
                np.where(v.wave.to_numpy() <= 4, q >= 4, q <= 2),
                np.nan,
            )
            rule = "Waves 1, 2, 4 at least 4. Wave 3 missing. Waves 5 to 9 at most 2. Checked against F09004."
        elif c == "mhas" and a in ["hearing", "shlt"]:
            upper = 6 if a == "hearing" else 5
            y = np.where(np.isin(q, np.arange(1, upper + 1)), q >= 4, np.nan)
            rule = f"At least 4 on a 1 to {upper} scale"
        else:
            lo = 0 if a == "sight" and c != "charls" else 1
            valid = np.isin(z, np.arange(lo, 6))
            y = np.where((valid & (z <= 2)).any(1), 1.0, np.where(valid.all(1), 0.0, np.nan))
            rule = f"At most 2 on a {lo} to 5 scale" + (
                ", positive if either distance is impaired, negative only if both intact"
                if len(names) > 1
                else ""
            )
        freq = coverage(y)
        keep = np.isfinite(y[~test]).mean() >= 0.70
        why = "coverage_pass" if keep else "train_coverage_below_70pct"
        if extra and keep:
            keep = len(I) + len(selected) < 22
            why = "fallback_to_22" if keep else "fallback_not_needed"
        records.append(
            dict(item=a, fields=names, rule=rule, include=bool(keep), reason=why, **freq)
        )
        if keep:
            vectors.append(y[:, None])
            selected.extend([a])
    out = np.concatenate(vectors, 1)
    assert out.shape[1] == len(I) + len(selected) and np.isin(out[np.isfinite(out)], [0, 1]).all()
    meta = dict(
        n_items=out.shape[1],
        base_items=I,
        added=selected,
        items=records,
        design="Require 70% coverage in training households. If the initial list yields fewer than 22 items, try walk1kma and then housewka.",
        coding="Use harmonized core coding. Reverse selected ordinal scales. In MHAS preserve hearing and self-rated health directions. In CHARLS the lowest two health levels denote poor health.",
    )
    return out, meta


def panels(c, base=None, details=False):
    d, v, I, Y, death, o = setup(c) if base is None else base
    tabs = {"func": (d, v, Y)}
    x, meta = extended(c, v, I, Y)
    e = Intervals(c, v, x, death)
    a = e.frame()
    a = a.loc[a.index.isin(d.index)].copy()
    for k in ["test", "edu", "state", "state_train", "group", "group_train"]:
        a[k] = v.loc[a.index, k]
    assert a.index.is_unique and a.cluster.equals(d.loc[a.index, "cluster"])
    tabs["ext"] = (a, v, x)
    info = dict(coverage=meta, anchor=None)
    if c in ["hrs", "elsa"]:
        u, ameta = anchor.full(c, v)
        lo, hi = (6, 15) if c == "hrs" else (1, 8)
        u[~v.wave.between(lo, hi).to_numpy()] = np.nan
        # reference anchor deliberately keeps all ages, at least one valid starting item.
        r = Intervals(c, v, u, death, full=True).frame(lo, hi, 0)
        for k in ["test", "edu", "state", "state_train", "group", "group_train"]:
            r[k] = v.loc[r.index, k]
        ameta["age_definition"] = (
            "Use all valid ages in the reference index. Do not stratify by diagnosis or education."
        )
        tabs["full"] = (r, v, u)
        info["anchor"] = ameta
    return (tabs, info) if details else tabs


def verify_coding(c):
    """Check direction against source fields only. Do not append, fill or modify any analysis field."""
    from src.harmonization.vital_mortality import _one

    src, key = MAIN[c]
    pa = manifest()
    movement = [
        "walkra",
        "walk1a" if c in ("hrs", "mhas") else "walk100a",
        "sita",
        "clim1a",
        "lifta",
        "pusha",
    ]
    if c == "charls":
        movement = ["lifta", "walk100a", "walk1kma", "housewka"]
    fields = {
        "hrs": ["shlt", "hearing", "sight", "painlv", "bmi"],
        "elsa": ["shlt", "hearing", "sight", "painlv", "mbmi"],
        "share": ["shlt", "hearing", "dsight", "nsight", "painlv", "bmi"],
        "charls": ["srh", "eyesight_distance", "eyesight_close", "hear"],
        "mhas": ["shlt", "hearing", "sight", "painlv", "bmi"],
    }[c]
    z = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", *movement, *fields])
    pairs = {}

    def check(file, s, w, v, a, op, field):
        ok = np.isfinite(v) & np.isfinite(a)
        if ok.sum() < 10:
            return
        x = v[ok]
        y = a[ok]
        if op == "reverse":
            matched = x == 6 - y
        elif op == "bmi":
            matched = ((x >= 30) | (x < 18.5)) == ((y >= 30) | (y < 18.5))
        elif op == "housework":
            matched = x == (y >= 2)
        else:
            matched = x == y
        agree = (x <= 2) == (y >= 4) if op == "reverse" else matched
        entry = pairs.setdefault(
            (s, file, field, op),
            dict(
                field=s,
                source=file,
                source_field=field,
                mapping=op,
                waves=[],
                all_agree=True,
                level_agreement=True,
                errors=0,
            ),
        )
        entry["waves"].append("W" + str(int(w)))
        entry["all_agree"] &= bool(agree.all())
        entry["level_agreement"] &= bool(matched.all())
        entry["errors"] += int((~matched).sum())

    for file in [src, "F12621"] if c == "hrs" else [src]:
        schema = {s.lower() for s in pq.ParquetFile(pa[file]).schema_arrow.names}
        check_fields = movement if c == "charls" else movement + fields
        cols = {
            int(w): {s: f"r{int(w)}{s}" for s in check_fields if f"r{int(w)}{s}" in schema}
            for w in sorted(z.wave.unique())
        }
        raw = _get(pa[file], [key, *[a for d in cols.values() for a in d.values()]])
        raw.index = _key(raw[key.lower()], c)
        assert raw.index.is_unique
        for w, m in cols.items():
            x = z.loc[z.wave == w]
            a = raw.reindex(_key(x[key.lower()], c))
            for s, f in m.items():
                if s in movement + ["painlv"]:
                    op = "same"
                elif s in ["bmi", "mbmi"]:
                    op = "bmi"
                elif c == "mhas" and s in ("shlt", "hearing"):
                    op = "same"
                elif c == "elsa" and s == "shlt" and w <= 4:
                    op = "same"
                else:
                    op = "reverse"
                check(file, s, w, x[s].to_numpy(float), a[f].to_numpy(float), op, "r{wave}" + s)
    if c == "charls":
        for w, file in enumerate(["F08791", "F08831", "F08868", "F08889", "F08908"], 1):
            m = (
                {
                    "eyesight_distance": "da033",
                    "eyesight_close": "da034",
                    "hear": "da039",
                    "srh": "da002",
                }
                if w != 5
                else {"srh": "da001", "housewka": "db012"}
            )
            a = _get(pa[file], [key, *m.values()])
            x = z.loc[z.wave == w]
            if w == 1:
                i = a.id.astype("string")
                a.id = i.str[:-2] + "0" + i.str[-2:]
            a = _one(a, key, c, _key(x[key.lower()], c))
            for s, f in m.items():
                check(
                    file,
                    s,
                    w,
                    x[s].to_numpy(float),
                    a[f].to_numpy(float),
                    "housework" if s == "housewka" else "reverse",
                    f,
                )
    assert set(r["field"] for r in pairs.values()) == set(movement + fields)
    assert all(r["all_agree"] for r in pairs.values())
    for entry in pairs.values():
        entry["disagreements"] = N(entry.pop("errors"))
    out = dict(
        all_agree=True,
        checks=list(pairs.values()),
        note="Compare overlapping observed levels and binary classifications. Reverse uses six minus the source level. Housework uses a threshold of two. Use only core items for the index.",
    )
    dump(WORK / f"{c}_coding.json", out)
    return out


def run(c):
    verify_coding(c)
    tabs, info = panels(c, details=True)
    n = int(tabs["func"][1].cluster.max() + 1)
    info.update(train={}, qc={}, train_qc={})
    draws = {}
    for kind, (d, _, _) in tabs.items():
        models = info["train"][kind] = {}
        q = info["train_qc"][kind] = {}
        for label, mask in groups(d, kind, True).items():
            b, q[label] = one(c, d.loc[mask & ~d.test], "ode", n, 0)
            models[label] = b[0] if b is not None else None
    dump(WORK / f"{c}_extensions_train.json", info)
    print(c, "Index model training complete", flush=True)
    for kind, (d, _, _) in tabs.items():
        q = info["qc"][kind] = {}
        for label, mask in groups(d, kind).items():
            b, q[label] = one(c, d.loc[mask], "ode", n, min(200, BOOTSTRAP_REPS))
            if b is not None:
                draws[kind + "__" + label] = b
            print(c, kind, label, q[label].get("rate"), flush=True)
    np.savez_compressed(DRAWS / f"{c}_extensions.npz", **draws)
    dump(WORK / f"{c}_extensions.json", info)
    return True
