"""Isolated runtime, read-only whitelist extraction and aggregate-only checkpoints."""

import json
import traceback
from pathlib import Path
from src.config import OUTPUT_DIR, SEED

OUT = OUTPUT_DIR
WORK = OUT / "cache"
import numpy as np
from src.harmonization.panel_builder import (
    COHORTS,
    N as N,
    rate as rate,
    read,
    Intervals,
    describe as describe,
)
from src.harmonization.mortality import death_end


def serial(x):
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, np.ndarray)):
        return [serial(z) for z in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def dump(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(serial(x), ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp.replace(p)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def base(c):
    v, I = read(c)
    Y = v[I].to_numpy(float)
    death = death_end(c, v, int(v.wave.max()))
    o = Intervals(c, v, Y, death)

    return v, I, Y, death, o


def get(c, extra=False):
    from src.harmonization.multimorbidity_design import build

    d, info = build(c, extra=extra, payload=base(c))

    d["cohort"] = c
    return d, info


def error(exc):
    print(
        type(exc).__name__,
        [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)],
        flush=True,
    )


def seed(c):
    return SEED + COHORTS.index(c)
