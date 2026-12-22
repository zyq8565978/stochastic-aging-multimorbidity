"""ELSA secondary five-item BADL only. Preserve the main index."""

import numpy as np

from src.config import manifest
from src.harmonization.vital_mortality import MAIN, _get, _key, _one

BADL = ["dressa", "batha", "eata", "beda", "toilta"]


def fix(v, Y):
    """Return an independent five-column matrix, restoring only missing W4 bathing."""
    out = np.array(Y[:, :5], dtype=float, copy=True)
    assert len(v) == len(out) and out.shape[1] == 5
    wave = v.wave.to_numpy() == 4
    if not wave.any():
        return out
    x = v.loc[wave]
    if all(k in x for k in BADL):
        assert np.array_equal(out[wave], x[BADL].to_numpy(float), equal_nan=True)
    file_no, key = MAIN["elsa"]
    paths = manifest()
    source = ["r4" + k for k in BADL]
    raw = _get(paths[file_no], [key, *source, "r4adlfive"])
    aligned = _one(raw, key, "elsa", _key(x.person, "elsa"))
    src = aligned[source].to_numpy(float)
    src = np.where(np.isin(src, [0.0, 1.0]), src, np.nan)
    current = out[wave]
    for j in (0, 2, 3, 4):
        assert np.array_equal(current[:, j], src[:, j], equal_nan=True)
    observed = np.isfinite(current[:, 1])
    assert np.array_equal(current[observed, 1], src[observed, 1])
    complete = np.isfinite(src).all(1)
    summed = aligned.r4adlfive.to_numpy(float)
    assert np.array_equal(src[complete].sum(1), summed[complete])
    current[~observed, 1] = src[~observed, 1]
    out[wave] = current
    return out
