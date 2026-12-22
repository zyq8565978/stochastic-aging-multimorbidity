"""Ascertain the first confirmed death after the final observed interview."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import manifest

MAIN = {
    "hrs": ("F12656", "hhidpn"),
    "elsa": ("F09004", "idauniqc"),
    "share": ("F13222", "mergeid"),
    "charls": ("F08915", "ID"),
    "mhas": ("F12859", "rahhidnp"),
}


def _count(n):
    return int(n) if n >= 10 else "<10"


def _key(s, c):
    keys = s.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if c == "charls":
        keys = keys.str.lstrip("0")
    if keys.isna().any() or keys.eq("").any():
        raise ValueError("Missing tracking key")
    return keys


def _num(x):
    return pd.to_numeric(x, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _lookup(paths, file, key, cols, c, index, dropdup=False):
    data = pq.ParquetFile(paths[file])
    actual = {a.lower(): a for a in data.schema_arrow.names}
    x = (
        data.read(columns=[actual[a.lower()] for a in [key, *cols]], use_threads=False)
        .to_pandas()
        .rename(columns=str.lower)
    )
    x.index = _key(x[key.lower()], c)
    if dropdup:
        x = x.loc[~x.index.duplicated(keep=False)]
    if not x.index.is_unique:
        raise ValueError("Nonunique tracking key")
    return x.reindex(index)


def death_end(c, v, cap, relax=False):
    c = c.lower()
    main, key = MAIN[c]
    paths = manifest()
    # The full panel is needed to rule out later real interviews, even for an
    # earlier administrative cut. There is at most one risk interval per death.
    person = _key(v.person, c)
    wave = _num(v.wave)
    if not np.all(np.isfinite(wave) & (wave == np.floor(wave))):
        raise ValueError("Invalid survey wave")
    wave = wave.astype(int)
    ws = sorted(np.unique(wave).tolist())
    ids = pd.Index(person.unique())
    if len(ids) != v.person.nunique() or pd.MultiIndex.from_arrays([person, wave]).has_duplicates:
        raise ValueError("Nonunique interview")
    code = ids.get_indexer(person)
    last = np.zeros(len(ids), dtype=int)
    np.maximum.at(last, code, wave)
    rows = np.flatnonzero(wave == last[code])
    if len(rows) != len(ids):
        raise ValueError("Ambiguous last interview")
    who = code[rows]
    lastrow = np.empty(len(ids), dtype=int)
    lastrow[who] = rows

    year, month = _num(v.year), _num(v.month)
    valid = (year >= 1990) & (year <= 2025) & (month >= 1) & (month <= 12)
    visit = np.where(valid, year + (month - 0.5) / 12, np.nan)
    start = visit[lastrow]
    middle = {w: float(np.nanmedian(visit[wave == w])) for w in ws}
    confirm = np.zeros(len(ids), dtype=int)
    next_visit = np.full(len(ids), np.nan)
    dur = np.full(len(v), np.nan)
    point = np.zeros(len(v), dtype=bool)
    status = [f"r{w}iwstat" for w in ws if not (c == "charls" and w == 5)]
    dates = ["radyear"] + ([] if c == "elsa" else ["radmonth"])
    other = {"hrs": ["radsrc"], "elsa": ["idauniq"]}.get(c, [])
    aux = _lookup(paths, main, key, status + dates + other, c, ids)
    sources = [main]
    y = _num(aux.radyear)
    m = _num(aux.radmonth) if c != "elsa" else np.full(len(ids), np.nan)
    note = {
        "hrs": "IWSTAT death. Only exit or spouse reports qualify for exact month assignment.",
        "elsa": "New death ascertainment ends at wave 6. Year-only reports are interval censored.",
        "share": "Link vital status and interview type. Do not bridge waves 2 and 4.",
        "charls": "Use tracking through wave 4 and calendar-confirmed exit reports in wave 5.",
        "mhas": "Exclude the gap from wave 2 to 3. Treat conflicting known dates as interval deaths.",
    }[c]
    if c == "hrs":
        m = np.where(np.isin(_num(aux.radsrc), [1, 2]), m, np.nan)
    elif c == "elsa":
        exit_dates = _lookup(
            paths, "F09123", "idauniq", ["raxyear"], c, pd.Index(_key(aux.idauniq, c))
        )
        y = np.where(np.isfinite(y), y, _num(exit_dates.raxyear))
        sources.append("F09123")
    elif c == "share":
        track = _lookup(
            paths,
            "F13220",
            key,
            [f"{f}_w{w}" for w in ws for f in ("deadoralive", "interview")],
            c,
            ids,
        )
        sources.append("F13220")
    elif c == "charls":
        china = _lookup(paths, "F08911", key, ["died"], c, ids)
        later = _lookup(
            paths, "F08906", key, ["exb001_1", "exb001_2", "exb002"], c, ids, dropdup=True
        )
        gregorian = _num(later.exb002) == 1
        y = np.where(last == 4, np.where(gregorian, _num(later.exb001_1), np.nan), y)
        m = np.where(last == 4, np.where(gregorian, _num(later.exb001_2), np.nan), m)
        sources += ["F08911", "F08906"]

    for w in ws:
        if w - 1 not in ws or w > int(cap) or (c == "mhas" and w == 3):
            continue
        if c == "charls" and w == 5:
            death = _num(china.died) == 1
        elif c == "share":
            i = _num(track[f"interview_w{w}"])
            d = _num(track[f"deadoralive_w{w}"])
            death = ((i == 2) | (d == 2)) & (i != 1)
        else:
            s = _num(aux[f"r{w}iwstat"])
            death = np.isin(s, [3, 5, 6] if c == "hrs" else [5, 6])
            if c == "hrs":
                death |= (_num(aux[f"r{w - 1}iwstat"]) == 2) & ~np.isin(s, [1, 2])
        mask = (last == w - 1) & death
        confirm[mask] = w
        next_visit[mask] = middle[w]

    # No inferred death from attrition or a date alone. If no credible month
    # exists, use the following wave's typical visit as a proxy upper endpoint.
    # For a known later death year extend that endpoint to include the year.
    selected = confirm > 0
    y_ok = (y >= np.floor(start)) & (y <= 2025) & (y == np.floor(y))
    m_ok = (m >= 1) & (m <= 12) & (m == np.floor(m))
    exact_dt = (y + (m - 0.5) / 12) - start
    exact = selected & y_ok & m_ok & (exact_dt > 0)
    upper = np.where(y_ok & (y > next_visit), y + 1, next_visit)
    dt = np.where(exact, exact_dt, upper - start)
    keep = selected & np.isfinite(dt) & (dt > 0)
    bounded = c in ("share", "charls", "mhas")
    if bounded and not relax:
        # The lower bound is a scheduled follow-up restriction, not delayed
        # entry at six months for confirmed exact deaths.
        keep &= dt <= 4.5
    dur[lastrow[keep]] = dt[keep]
    point[lastrow[keep & exact]] = True
    if np.any(np.isfinite(dur) & (wave >= cap)) or np.any(point & ~np.isfinite(dur)):
        raise ValueError("Death outside the administrative risk interval")
    chosen = np.unique(confirm[keep]).tolist()
    active = [int(w) for w in chosen if (keep & (confirm == w)).sum() >= 10]
    info = {
        "sources": sources,
        "note": note,
        "risk_set": "Death requires positive evidence in the next wave after the final interview.",
        "endpoint": "Use mid-month timing or an interval to the next median interview, extended to year-end when appropriate.",
        "time_filter": (
            "Keep early confirmed deaths and intervals of up to 4.5 years."
            if bounded
            else "Positive durations."
        ),
        "cap_wave": int(cap),
        "last_confirmation_wave": max(active, default=None),
        "confirmed_before_time_filter": _count(selected.sum()),
        "removed_for_time": _count((selected & ~keep).sum()),
        "month_deaths": _count((keep & exact).sum()),
        "interval_deaths": _count((keep & ~exact).sum()),
    }
    if 0 < (selected & ~keep).sum() < 10:
        info["confirmed_before_time_filter"] = None
    return dur, point, info
