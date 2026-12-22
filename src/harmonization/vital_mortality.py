"""Case-insensitive whitelist readers for the five panels."""

from src.config import DATA_ROOT
from src.harmonization.mortality import MAIN as MAIN, _key, _count as _count
import pyarrow.parquet as pq

ROOT = DATA_ROOT


def _get(path, keys):
    f = pq.ParquetFile(path)
    names = {c.lower(): c for c in f.schema_arrow.names}
    return (
        f.read(columns=[names[k.lower()] for k in keys], use_threads=False)
        .to_pandas()
        .rename(columns=str.lower)
    )


def _one(x, key, cohort, index):
    x.index = _key(x[key.lower()], cohort)
    if not x.index.is_unique:
        raise ValueError("nonunique tracking key")
    return x.reindex(index)
