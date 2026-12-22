"""Longitudinal covariate availability. Only summary values leave memory."""

import numpy as np
import pandas as pd

from src.config import manifest
from src.harmonization.vital_mortality import MAIN, ROOT, _get, _key, _one

# Columns follow the core person-wave linkage. Wealth and income are
# time-varying fields: the first-visit wealth tertile is not a repeated measure.
FIELDS = {
    "hrs": ("mstath", "hhres", "atotb", "itot", ["pa"]),
    "elsa": ("mstath", "hhhres", "hatotb", "hitot", ["mdactx_e", "vgactx_e"]),
    "share": ("mstath", "hhres", "hhatotb", "hhitothhinc", ["mdactx", "vgactx"]),
    "charls": ("marry", "family_size", "hatotfa", "income_total", ["mdactx_c", "vgactx_c"]),
    "mhas": ("mstath", "hhres", "atotb", "itot", ["vigact"]),
}


def _wide(c, v, fields):
    src, key = MAIN[c]
    paths = manifest()
    d = _one(_get(paths[src], [key, *fields.values()]), key, c, _key(v.person, c))
    out = np.full(len(v), np.nan)
    for wave, name in fields.items():
        mask = v.wave.to_numpy() == wave
        out[mask] = pd.to_numeric(d[name], errors="coerce").to_numpy(dtype=float)[mask]
    return out


def _share_smoking(v, s, idx):
    """Check native fields before separately flagging a conditional derivative."""
    key = MAIN["share"][1]
    src = manifest()
    people = _key(v.person, "share")
    obs = s.smoken.isin([0, 1])
    hsmoke = _wide("share", v, {6: "r6smoken", 7: "r7smoken"})
    hev = _wide("share", v, {6: "r6smokev", 7: "r7smokev"})
    for w, k in [(6, "F13388"), (7, "F13424")]:
        use = v.wave.eq(w)
        d = _one(_get(src[k], [key, "br001_", "br002_"]), key, "share", people).reset_index(
            drop=True
        )
        direct = use & (d.br001_.eq(5) | d.br002_.isin([1, 5]))
        assert not (direct & ~obs).any()
        assert not (use & np.isin(hsmoke, [0, 1]) & ~obs).any()
        assert not (direct & obs & d.br002_.eq(1).ne(s.smoken.eq(1))).any()
        assert not (use & s.smoken.eq(1) & (hev == 0)).any()
    easy = _get(src["F13562"], [key, "wave", "smoking", "ever_smoked"])
    easy.index = pd.MultiIndex.from_arrays([_key(easy[key.lower()], "share"), easy.wave])
    assert easy.index.is_unique
    easy = easy.reindex(idx).reset_index(drop=True)
    inferred = v.wave.isin([6, 7]) & ~obs & (hev == 0) & easy.smoking.eq(5) & easy.ever_smoked.eq(5)
    return obs | inferred


def prepare(c, v, I, Y):
    assert v.index.equals(pd.RangeIndex(len(v))) and Y.shape == (len(v), len(I))
    key = MAIN[c][1]
    m, h, a, y, act = FIELDS[c]
    fields = [m, h, a, y, *act, "smoken"]
    s = _get(ROOT / "core" / f"{c}.parquet", [key, "wave", *fields])
    s.index = pd.MultiIndex.from_arrays([_key(s[key.lower()], c), s.wave])
    idx = pd.MultiIndex.from_arrays([_key(v.person, c), v.wave])
    assert s.index.is_unique and idx.is_unique and idx.isin(s.index).all()
    s = s[fields].reindex(idx).astype(float).reset_index(drop=True)

    # All f values require 80% item completeness, including intermediate t2.
    valid = np.isfinite(Y).sum(axis=1) >= int(np.ceil(0.8 * len(I)))
    av = pd.DataFrame(
        dict(
            age=np.isfinite(v.age),
            sex=v.sex.isin([0, 1]),
            education=v.edu.isin([1, 2, 3]),
            f=valid & np.isfinite(v.f),
        )
    )
    badl = ["dressa", "batha", "eata", "beda", "toilta"]
    for k in badl:
        av[k] = np.isin(Y[:, I.index(k)], [0.0, 1.0])
    av["badl5"] = av[badl].all(axis=1)
    dx = [
        k
        for k in "hibpe diabe cancre lunge hearte stroke arthre".split()
        if c != "mhas" or k != "hearte"
    ]
    for k in dx:
        av[k] = v[k].isin([0, 1])
    av["diseases"] = av[dx].all(axis=1)
    assert np.array_equal(av.diseases.to_numpy(), v.disease_n.notna().to_numpy())
    av["cognition"] = np.isfinite(v.recall)
    av["cognitive_screen"] = v.cog_positive.isin([0.0, 1.0])
    av["marriage"] = s[m].isin(range(1, 9))
    av["hhsize"] = s[h].ge(1) & s[h].mod(1).eq(0)
    av["wealth"] = np.isfinite(s[a])
    av["income"] = np.isfinite(s[y])
    if c == "charls":
        av["nonhousing_financial"] = av["wealth"]
        av["wealth"] = np.isfinite(
            _wide(c, v, {1: "hh1atotb", 2: "hh2atotb", 3: "h3atotb", 4: "h4atotb"})
        )
    elif c == "share":
        av["income"] = av["income"] | np.isfinite(_wide(c, v, {1: "hh1itot"}))
    av["economic_primary"] = av["income"] if c == "charls" else av["wealth"]
    codes = {
        "hrs": [0, 1],
        "mhas": [0, 1],
        "charls": range(8),
        "elsa": range(2, 6),
        "share": range(2, 6),
    }[c]
    av["activity"] = s[act].isin(codes).all(axis=1)
    av["activity_any_protocol"] = av["activity"]
    if c == "hrs":
        av["activity_any_protocol"] = av["activity"] | np.isin(
            _wide(c, v, {5: "r5vigact", 6: "r6vigact"}), [0.0, 1.0]
        )
    av["smoking"] = s.smoken.isin([0, 1])
    core = [
        "age",
        "sex",
        "education",
        "f",
        "badl5",
        "diseases",
        "cognition",
        "marriage",
        "hhsize",
        "smoking",
    ]
    av["complete"] = av[core + ["activity", "wealth", "income"]].all(axis=1)
    av["primary_complete"] = av[core + ["activity", "economic_primary"]].all(axis=1)
    av["broad_complete"] = av[core + ["activity_any_protocol", "economic_primary"]].all(axis=1)
    if c == "share":
        av["smoking_easy_consensus"] = _share_smoking(v, s, idx)
        av["complete_easy_consensus"] = av[
            [k for k in core if k != "smoking"]
            + ["smoking_easy_consensus", "activity", "wealth", "income"]
        ].all(axis=1)
        assert (av.complete <= av.complete_easy_consensus).all()
    assert (av.complete <= av.primary_complete).all() and (
        av.primary_complete <= av.broad_complete
    ).all()
    assert not av.isna().any().any() and av.index.equals(v.index)
    return av.astype(bool)


def _safe(mask, people):
    return mask.sum() >= 10 and np.unique(people[mask]).size >= 10


def _count(mask, people):
    return int(mask.sum()) if _safe(mask, people) else "<10"


def _rate(mask, people):
    if len(people) < 10 or np.unique(people).size < 10:
        return "<10"
    if not _safe(mask, people):
        return "<10 valid"
    if not _safe(~mask, people):
        return "<10 missing"
    return float(mask.mean())


def summarize(avail, w):
    n = len(w)
    four = "i3" in w.columns
    people = w.pid.to_numpy()
    risk = np.ones(n, bool)
    if four:
        risk = w.i2.to_numpy(dtype=int) >= 0
    nr = int(risk.sum())
    rp = people[risk]
    out = {"n_cov_windows": _count(np.ones(n, bool), people), "n_cov_risk": _count(risk, people)}
    fields = list(avail.columns)
    mat = avail.to_numpy(dtype=bool)
    joint = np.ones((nr, len(fields)), bool)
    for t in range(3 if four else 2):
        rows = w["i" + str(t)].to_numpy(dtype=int)
        if t == 2:
            rows = rows[risk]
        assert ((rows >= 0) & (rows < len(avail))).all()
        sample = mat[rows]
        ids = rp if t == 2 else people
        for key, seen in zip(fields, sample.T):
            val = _rate(seen, ids)
            if key == "f" and t <= 1 and np.unique(ids).size >= 10:
                assert seen.all()
                val = "design_complete"
            out[f"rate_cov_t{t}_{key}"] = val
        joint &= sample if t == 2 else sample[risk]
    masks = dict(zip(fields, joint.T))
    for key, seen in masks.items():
        val = _rate(seen, rp)
        if not four and key == "f" and np.unique(rp).size >= 10:
            val = "design_complete"
        out[f"rate_cov_joint_{key}"] = val
    variants = [("complete", ""), ("primary_complete", "primary_"), ("broad_complete", "broad_")]
    if "complete_easy_consensus" in masks:
        variants.append(("complete_easy_consensus", "easy_consensus_"))
    for key, prefix in variants:
        overall = np.zeros(n, bool)
        overall[risk] = masks[key]
        out["n_cov_joint_" + key] = _count(overall, people)
        out["rate_cov_joint_" + prefix + "all"] = _rate(overall, people)
        out["rate_cov_joint_" + prefix + "risk"] = _rate(masks[key], rp)
    return out
