"""Objective overlap on exactly the Table 1 three-wave windows. No files written.
Read-only source fields: core data, harmonized failure flags, ELSA nurse files.
Only aggregate counts leave audit(). Missing status and zero are never interchanged.
"""

import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import manifest
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key

GROUPS = ("Low_Low", "Low_High", "High_Low", "High_High")
MEASURES = ("handgrip", "gait_speed", "chair_stand", "PEF")
WAVES = {
    "hrs": (range(7, 15), range(7, 15), (), range(7, 15)),
    "elsa": ((2, 4, 6, 8, 9), range(1, 10), (2, 4, 6), (2, 4, 6)),
    "share": ((1, 2, 4, 5, 6, 7, 8), (1, 2), (2, 5), (2, 4, 6)),
    "charls": ((1, 2, 3),) * 4,
    "mhas": ((3,), (3,), (), ()),
}
SOURCE = {
    "hrs": "F12621",
    "elsa": "F09004",
    "share": "F13222",
    "charls": "F08915",
    "mhas": "F12859",
}
GAIT_AGE = {
    "hrs": "Age >=65 years, subsample in wave 7",
    "elsa": "Age >=60 years",
    "share": "Age >=76 in wave 1, >=75 in wave 2",
    "charls": "Age >=60 years",
    "mhas": "Wave 3 subsample, no additional restriction",
}
GRIP = (
    "Maximum grip across hands, valid range (0, 100] kg. Use trials if summary missing or invalid. "
)
WALK = "Positive mean time over a fixed distance under the age criterion. "
CHAIR = "Positive time for five completed stands. "
UNAVAIL = "Measurement unavailable."
PROTOCOL = {
    "hrs": (
        GRIP + "Subsample in wave 7, rotating examination groups thereafter, no wave 15.",
        WALK + "98.5 inches. Screening changed in wave 12, no wave 15.",
        UNAVAIL,
        "Peak flow maximum. Exclude values top-coded at 890 from wave 12 onward.",
    ),
    "elsa": (
        GRIP + "Link each nurse examination in waves 8 and 9 to its actual wave.",
        WALK + "Eight feet at the main interview.",
        CHAIR + "Nurse examination.",
        "Peak flow in waves 2 and 4. Do not pair across the wave 6 device change.",
    ),
    "share": (
        GRIP + "Subsample in wave 7.",
        WALK + "2.5 m in waves 1 and 2.",
        CHAIR + "Time limited to 60 seconds.",
        "Peak flow waves 2, 4, 6 are nonconsecutive.",
    ),
    "charls": (
        GRIP + "No measurements in waves 4 and 5.",
        WALK + "2.5 m.",
        CHAIR,
        "Peak flow maximum, only waves 2 and 3 can be paired.",
    ),
    "mhas": (GRIP + "Wave 3 subsample.", WALK + "3 m in wave 3 subsample.", UNAVAIL, UNAVAIL),
}


def _maxgrip(x):
    # Identical availability to the grip analysis, without deriving changes.
    trial = x[[s for s in x if re.match("[lr]grip[1-3]$", s)]].to_numpy(float)
    left_right = x[["lgrip", "rgrip"]].to_numpy(float)
    summary = np.where(np.isfinite(left_right), left_right, -np.inf).max(axis=1)
    return ((summary > 0) & (summary <= 100)) | np.any((trial > 0) & (trial <= 100), axis=1)


def _read(c, v):
    path = ROOT / "core" / f"{c}.parquet"
    cols = {s.lower() for s in pq.ParquetFile(path).schema_arrow.names}
    key = MAIN[c][1].lower()
    names = [
        key,
        "wave",
        "lgrip",
        "rgrip",
        *[f"{k}grip{i}" for k in "lr" for i in range(1, 4 if c == "elsa" else 3)],
    ]
    names.extend(k for k in ["wspeed", "puff", "chr5sec", "chr5num", "chrnum"] if k in cols)
    z = _get(path, names).sort_values([key, "wave"], ignore_index=True)
    assert np.array_equal(z[key], v.person) and np.array_equal(z.wave, v.wave)
    native = manifest()
    h = native[SOURCE[c]]
    fields = [key] + (["idauniq"] if c == "elsa" else [])
    fields.extend(
        k.lower()
        for k in pq.ParquetFile(h).schema_arrow.names
        if re.match(r"r\d+(?:grip|walk|chr5?|puff)(?:sft|tryu)(?:_e)?$", k, re.I)
    )
    raw = _get(h, fields)
    # Select wave-specific flags without expanding all native columns across all visits.
    keys = _key(v.person, c)
    raw.index = _key(raw[key], c)
    assert raw.index.is_unique
    waves = v.wave.to_numpy(int)
    age = v.age.to_numpy(float)
    data = {}
    for j, kind in enumerate(MEASURES):
        ww = WAVES[c][j]
        planned = np.isin(waves, ww)
        eligible = np.ones(len(v), bool)
        valid = np.zeros(len(v), bool)
        if j == 0:
            valid = _maxgrip(z)
        if j == 1:
            valid = z.wspeed.gt(0).to_numpy() & np.isfinite(z.wspeed.to_numpy(float))
            if c == "share":
                eligible = age >= np.where(waves == 1, 76, 75)
            elif c != "mhas":
                eligible = age >= (65 if c == "hrs" else 60)
        if j == 2 and ww:
            valid = z.chr5sec.gt(0).to_numpy() & np.isfinite(z.chr5sec.to_numpy(float))
            for k in ["chr5num", "chrnum"]:
                if k in z:
                    valid &= z[k].ge(5).to_numpy()
            if c == "share":
                valid &= z.chr5sec.le(60).to_numpy()
                eligible = (waves != 2) | (age < 75)
        if j == 3 and ww:
            valid = z.puff.gt(0).to_numpy() & np.isfinite(z.puff.to_numpy(float))
            if c == "hrs":
                valid &= ~((waves >= 12) & z.puff.eq(890).to_numpy())
        # Preserve the original core availability to expose impacts of the two ELSA exceptions.
        core = valid.copy()
        stem = ["grip", "walk", "chr5" if c == "charls" else "chr", "puff"][j]
        safe = np.zeros(len(v), bool)
        tried = np.zeros(len(v), bool)
        safety_codes = []
        attempt_codes = []
        for wave in ww:
            if c == "elsa" and j == 0 and wave in [8, 9]:
                continue
            take = np.flatnonzero(waves == wave)
            flag = "_e" if c == "elsa" and j == 3 and wave == 6 else ""
            for role, out, codes in [("sft", safe, safety_codes), ("tryu", tried, attempt_codes)]:
                field = f"r{wave}{stem}{role}{flag}"
                if field in raw:
                    out[take] = raw[field].reindex(keys.iloc[take]).eq(1).to_numpy()
                    codes.append(field)
        if c == "elsa" and j in [0, 3]:
            links = raw.idauniq.reindex(keys).reset_index(drop=True)
            if j == 0:
                items = [f"mmgs{k}{i}" for k in "dn" for i in [1, 2, 3]]
                nurse = _get(
                    native["F09121"], ["idauniq", "wave", "mmgssta", "mmgswil", "mmgsprpa", *items]
                )
                nurse = nurse.set_index(["idauniq", "wave"], verify_integrity=True)
                pick = np.flatnonzero(np.isin(waves, [8, 9]))
                match = nurse.reindex(pd.MultiIndex.from_arrays([links.iloc[pick], waves[pick]]))
                x = match[items].to_numpy(float)
                valid[pick] = np.any((x > 0) & (x <= 100), axis=1)
                safe[pick] = (
                    match.mmgssta.eq(4) | match.mmgswil.eq(3) | match.mmgsprpa.eq(1)
                ).to_numpy()
                safety_codes.append("W8/9 mmgssta=4 or mmgswil=3 or mmgsprpa=1")
            else:
                nurse = _get(native["F09172"], ["idauniq", "htpef"]).set_index(
                    "idauniq", verify_integrity=True
                )
                pick = np.flatnonzero(waves == 6)
                a = nurse.htpef.reindex(links.iloc[pick]).to_numpy(float)
                valid[pick] = (a > 0) & np.isfinite(a)
        assert not np.any(valid & ~planned)
        data[kind] = (valid, eligible, planned, safe, tried, core, safety_codes, attempt_codes)
    return data


def audit(c, v, w, include_all=False):
    """Counts use windows. The distinct-person support rule also applies to measured pairs."""
    data = _read(c, v)
    i = w.i1.to_numpy(int)
    dest = w.i2.to_numpy(int)
    t = dest.clip(min=0)
    live = dest >= 0
    dead = w.dead.to_numpy(bool)
    pid = w.pid.to_numpy()
    wave = v.wave.to_numpy(int)
    dt = w.dt12.to_numpy(float)
    assert not (dead & live).any()
    assert np.all(w.w2.to_numpy()[live] == wave[t[live]])
    assert np.all(v.pid.to_numpy()[i] == pid) and np.all(v.pid.to_numpy()[t[live]] == pid[live])
    assert np.all(wave[i] + 1 == w.w2.to_numpy())
    assert np.all(np.isfinite(dt[live]) & (dt[live] > 0))
    rows = []
    for j, k in enumerate(MEASURES):
        val, eligible, planned, safe, tried, core, sc, tc = data[k]
        ww = WAVES[c][j]
        known = np.isin(w.w2.to_numpy(), ww)
        sampled = live & known
        assert np.array_equal(sampled, live & planned[t])
        # Distinct reasons at t2: death, no qualifying live interview, wave without measurement,
        # age outside the prespecified protocol, measured, explicit safety, failed attempt, remaining.
        y1 = val[i] & eligible[i]
        y2 = live & val[t] & eligible[t]
        comp = np.ones(len(w), bool)
        if c == "elsa" and j == 3:
            comp = (wave[i] == 6) == (wave[t] == 6)
        pair = y1 & y2 & comp
        anypair = val[i] & live & val[t] & comp
        nomodule = live & ~known
        outside = sampled & ~eligible[t] & np.isfinite(v.age.to_numpy(float)[t])
        safety = sampled & ~outside & ~y2 & safe[t]
        failed = sampled & ~outside & ~y2 & ~safety & tried[t]
        other = sampled & ~outside & ~y2 & ~safety & ~failed
        absent = ~live & ~dead
        assert (
            np.stack([dead, absent, nomodule, outside, y2, safety, failed, other]).sum(0) == 1
        ).all()
        adjacent = any(
            (a + 1 in ww) and (c != "mhas" or a != 2) and (c != "share" or a != 2) for a in ww
        )
        for g in ("All",) + GROUPS if include_all else GROUPS:
            at = np.ones(len(w), bool) if g == "All" else w.group.eq(g).to_numpy()

            def count(mask, unique=False):
                ok = mask & at
                n = int(ok.sum())
                if n < 10:
                    return "<10"
                p = len(np.unique(pid[ok]))
                if p < 10:
                    return "<10"
                return int(p) if unique else n

            total = count(at)
            assert not np.any(pair & ~anypair)
            assert adjacent or not pair.any()
            rows.append(
                dict(
                    cohort=c,
                    group=g,
                    measure=k,
                    n_windows=total,
                    n_people=count(at, True),
                    n_t1_valid=count(y1),
                    n_paired=count(pair),
                    n_paired_people=count(pair, True),
                    n_t2_valid=count(y2),
                    n_t2_health_safety=count(safety) if sc else "not distinguished",
                    n_t2_tried_unable=count(failed) if tc else "not distinguished",
                    n_t2_death=count(dead),
                    n_t2_wave_not_measured=count(nomodule),
                    n_t2_age_outside=count(outside),
                    n_t2_other_missing=count(other),
                    n_t2_no_eligible_interview=count(absent),
                    n_t2_design_or_ordinary_missing=count(nomodule | outside | other),
                    n_t1_measured_any_age=count(val[i]),
                    n_paired_any_age=count(anypair),
                    n_paired_valid_f_t2=count(pair & w.valid2.to_numpy(bool)),
                    n_t1_core_only=count(core[i] & eligible[i]),
                    n_paired_core_only=count(
                        core[i] & eligible[i] & live & core[t] & eligible[t] & comp
                    ),
                    test_waves=",".join(f"W{x}" for x in ww) if ww else "none",
                    age_criterion=GAIT_AGE[c]
                    if j == 1
                    else (
                        "Age <75 in wave 2, no restriction in wave 5"
                        if c == "share" and j == 2
                        else ("no additional restriction" if ww else "not measured")
                    ),
                    safety_fields=" / ".join(sc) if sc else "not distinguished",
                    attempt_fields=" / ".join(tc) if tc else "not distinguished",
                    source="core + "
                    + SOURCE[c]
                    + (
                        " + F09121"
                        if c == "elsa" and j == 0
                        else " + F09172"
                        if c == "elsa" and j == 3
                        else ""
                    ),
                    protocol=PROTOCOL[c][j],
                )
            )
    return rows
