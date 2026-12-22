"""Pridham et al. 2412.07795v3 Tables S1–S2: ordered binary FI anchors.

Only whitelisted columns of the harmonized releases and the skip-tag sidecar
are read. Key columns are temporary, never returned. Do not reuse this FI
as the outcome of a disease-stratified analysis.
"""

from src.config import manifest
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


SOURCE = {"hrs": ("F12656", "hhidpn"), "elsa": ("F09004", "idauniqc")}
ITEMS = {
    "hrs": (
        "armsa arthre batha bathh beda bede bedh cancre chaira clim1a climsa "
        "diabe dimea dressa dressh eata eath hearte hibpe homcar hosp lifta "
        "lunge moneya nhmliv nrshom outpt phonea pusha shlt shopa spcfac "
        "stoopa stroke toilta toilth walk1a walkra walkre walkrh walksa"
    ).split(),
    "elsa": (
        "walk100a sita chaira climsa clim1a stoopa armsa pusha lifta dimea "
        "dressa walkra batha eata beda toilta mapa mealsa shopa phonea medsa "
        "housewka moneya shlt sight hearing lunge asthmae arthre osteoe cancre "
        "parkine psyche alzhe demene hibpe angine hrtatte conhrtfe hrtmre "
        "hrtrhme diabe stroke"
    ).split(),
}
assert len(set(ITEMS["hrs"])) == 41 and len(set(ITEMS["elsa"])) == 43


def _keys(x):
    s = x.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if s.isna().any() or s.eq("").any():
        raise ValueError("Anchor linkage unavailable")
    return pd.Index(s)


def _fill_equipment(x, sidecar, waves):
    """Interpret a restricted subset of structural skips as no equipment.

    This is a local coding assumption, not specified by Table S1. Never
    infer zero merely from absence of difficulty or overwrite known use.
    """
    link = {"bede": "beda", "walkre": "walkra"}
    candidates = {f"r{w}{item}": f"r{w}{base}" for w in waves for item, base in link.items()}
    cols = ["variable", "tag", "start_row_1based", "end_row_1based"]
    ranges = pq.read_table(
        sidecar,
        columns=cols,
        use_threads=False,
        filters=[("variable", "in", list(candidates)), ("tag", "=", "s")],
    ).to_pandas()
    if set(ranges.variable) != set(candidates):
        raise ValueError("Recheck equipment skip-tag release")
    # Sidecar ranges refer to unsorted rows in the original wide table.
    for item, block in ranges.groupby("variable"):
        lo = block.start_row_1based.to_numpy(dtype=int) - 1
        hi = block.end_row_1based.to_numpy(dtype=int)
        if (lo < 0).any() or (hi > len(x)).any() or (hi <= lo).any():
            raise ValueError("Invalid skip-tag offsets")
        change = np.zeros(len(x) + 1, np.int32)
        np.add.at(change, lo, 1)
        np.add.at(change, hi, -1)
        mask = np.cumsum(change)[:-1] > 0
        if x.loc[mask, item].notna().any():
            raise ValueError("Unexpected observed value in skipped items")
        x.loc[mask & x[candidates[item]].eq(0), item] = 0


def full(c, v, skip_zero=True):
    """Return a visit-aligned binary deficit array and disclosure-safe metadata."""
    source, key = SOURCE[c]
    items = ITEMS[c]
    waves = sorted(map(int, v.wave.unique()))
    path = manifest()[source]
    eu = {1, 3} if c == "elsa" else set()
    columns = {
        w: [f"r{w}" + ("shlta" if w in eu and a == "shlt" else a) for a in items] for w in waves
    }
    wide = pq.ParquetFile(path)
    schema = {s.lower(): s for s in wide.schema_arrow.names}
    pick = [key] + [s for block in columns.values() for s in block]
    x = (
        wide.read(columns=[schema[s] for s in pick], use_threads=False)
        .to_pandas()
        .rename(columns=str.lower)
    )
    if c == "hrs" and skip_zero:
        _fill_equipment(x, manifest("tag_path")[source], waves)
    ix = _keys(x.pop(key))
    if not ix.is_unique:
        raise ValueError("Nonunique anchor keys")
    loc = ix.get_indexer(_keys(v.person))
    if (loc < 0).any():
        raise ValueError("Unlinked anchor visit")
    a = np.full((len(v), len(items)), np.nan, dtype=float)
    for w in waves:
        take = v.wave.to_numpy() == w
        y = x[columns[w]].to_numpy(dtype=float, na_value=np.nan)[loc[take]]
        thresholds = {"shlt": (3 if w in eu else 4, 5)}
        if c == "elsa":
            thresholds.update(sight=(4, 6), hearing=(4, 5))
        for name, (cut, upper) in thresholds.items():
            j = items.index(name)
            z = y[:, j]
            y[:, j] = np.where(np.isin(z, np.arange(1, upper + 1)), z >= cut, np.nan)
        y[~np.isin(y, (0, 1))] = np.nan
        a[take] = y
    if np.any(np.isfinite(a).sum(axis=0) < 10):
        raise ValueError("Insufficient coverage of anchor item")
    rule = (
        (
            "Self-rated health at least 4. For equipment, structural skips with confirmed absence of difficulty "
            "are treated as non-use. Retain all observed responses."
            if skip_zero
            else "Self-rated health at least 4. Equipment skips remain missing."
        )
        if c == "hrs"
        else "Health at least 3 on shlta in waves 1 and 3 and at least 4 on shlt elsewhere. Sensory impairment at least 4. "
        "Harmonized diagnoses remain separate."
    )
    ref = v.wave.to_numpy() >= 6 if c == "hrs" else v.wave.to_numpy() <= 8
    measured = np.isfinite(a[ref])
    meta = {
        "source": source,
        "items": items,
        "n_items": len(items),
        "reference": "https://arxiv.org/pdf/2412.07795v3#page=" + ("20" if c == "hrs" else "21"),
        "table": "S1" if c == "hrs" else "S2",
        "mapping_in_table_order": {
            str(j): (
                "r{w}shlta (1,3), r{w}shlt (others)"
                if c == "elsa" and item == "shlt"
                else "r{w}" + item
            )
            for j, item in enumerate(items, 1)
        },
        "note": rule
        + " Remaining items accept binary responses only. Restrict transitions to evaluable items.",
        "coverage_base": "Core interviews in the reference waves before age and transition restrictions.",
        "coverage": round(float(measured.mean()), 6) if measured.size else None,
    }
    return a, meta
