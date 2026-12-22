"""Portable settings and access to the local harmonized cohort catalogue."""

from pathlib import Path
import csv
import os

import yaml


class InputError(ValueError):
    """A required file or configuration value is unavailable."""


DATA_ROOT = Path(os.environ.get("COHORT_DATA_ROOT") or "data").expanduser().resolve()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR") or "outputs").expanduser().resolve()
SEED = int(os.environ.get("AGING_SEED", "260215"))
BOOTSTRAP_REPS = int(os.environ.get("AGING_BOOTSTRAP_REPS", "500"))


def configure(config=None, data_dir=None, output_dir=None, bootstrap_reps=None, seed=None):
    """Resolve command line, environment and YAML settings, in descending precedence."""
    global DATA_ROOT, OUTPUT_DIR, BOOTSTRAP_REPS, SEED
    settings = {}
    path = Path(config or "config.yaml").expanduser()
    if config or path.is_file():
        try:
            with path.open(encoding="utf-8-sig") as f:
                settings = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError, UnicodeError) as exc:
            raise InputError("Cannot read the settings file. Check config.example.yaml.") from exc
        if not isinstance(settings, dict):
            raise InputError("Expected a YAML mapping of settings.")
        settings = {str(k).lower(): v for k, v in settings.items()}
        if set(settings) - {"cohort_data_root", "output_dir", "seed", "bootstrap_reps"}:
            raise InputError("Unknown setting. See config.example.yaml for supported keys.")

    def resolve(value, key, default):
        override = value or os.environ.get(key)
        if override:
            return Path(override).expanduser().resolve()
        value = settings.get(key.lower())
        if not value:
            if default is None:
                raise InputError("Set --data-dir or COHORT_DATA_ROOT to a licensed data directory.")
            return Path(default).resolve()
        if not isinstance(value, str):
            raise InputError("Directory settings must be strings.")
        return (path.resolve().parent / Path(value).expanduser()).resolve()

    DATA_ROOT = resolve(data_dir, "COHORT_DATA_ROOT", None)
    OUTPUT_DIR = resolve(output_dir, "OUTPUT_DIR", "outputs")
    if not DATA_ROOT.is_dir():
        raise InputError("The cohort data directory is missing.")
    if OUTPUT_DIR.is_relative_to(DATA_ROOT) or DATA_ROOT.is_relative_to(OUTPUT_DIR):
        raise InputError("Use separate, non-overlapping data and output directories.")
    if OUTPUT_DIR.is_file():
        raise InputError("The output location must be a directory.")
    BOOTSTRAP_REPS = (
        bootstrap_reps if bootstrap_reps is not None else settings.get("bootstrap_reps", 500)
    )
    SEED = seed if seed is not None else settings.get("seed", 260215)
    if type(BOOTSTRAP_REPS) is not int or BOOTSTRAP_REPS < 20:
        raise InputError("At least 20 bootstrap draws are needed for interval summaries.")
    if type(SEED) is not int or SEED < 0:
        raise InputError("The seed must be a nonnegative integer.")
    os.environ.update(
        COHORT_DATA_ROOT=str(DATA_ROOT),
        OUTPUT_DIR=str(OUTPUT_DIR),
        AGING_SEED=str(SEED),
        AGING_BOOTSTRAP_REPS=str(BOOTSTRAP_REPS),
    )


def manifest(column="parquet_path"):
    """Return a file identifier to path mapping. Resolve relative paths at the data root."""
    records = {}
    keys = set()
    try:
        with (DATA_ROOT / "cohort_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"file_id", column}.issubset(reader.fieldnames or []):
                raise InputError(f"cohort_manifest.csv requires file_id and {column}.")
            for row in reader:
                name = (row.get("file_id") or "").strip()
                raw = (row.get(column) or "").strip()
                if not name or name in keys:
                    raise InputError("Manifest file identifiers must be nonempty and unique.")
                keys.add(name)
                if raw:
                    records[name] = str((DATA_ROOT / Path(raw).expanduser()).resolve())
    except (OSError, csv.Error, UnicodeError) as exc:
        raise InputError("Cannot read cohort_manifest.csv under the data root.") from exc
    return records


def preflight(stage):
    """Fail before fitting if the local data release is incomplete."""
    names = ["hrs", "elsa", "share", "charls", "mhas"]
    if stage in ("all", "dynamics"):
        names.append("klosa")
    missing = [name for name in names if not (DATA_ROOT / "core" / (name + ".parquet")).is_file()]
    if missing:
        raise InputError("Missing core Parquet panels for " + ", ".join(missing) + ".")
    sources = manifest()
    required = set("F12656 F12621 F09004 F09123 F13220 F13222 F08906 F08911 F08915 F12859".split())
    if stage in ("all", "dynamics"):
        required.update("F12669 F12687 F12699 F12710 F12712 F12727 F12739".split())
    if stage in ("all", "scarring_causal"):
        required.update("F09121 F09172 F13388 F13424 F13562".split())
    if stage in ("all", "tipping"):
        required.update("F08791 F08831 F08868 F08889 F08908".split())
        if not Path(manifest("tag_path").get("F12656", "")).is_file():
            raise InputError(
                "Missing HRS skip tags. Set tag_path for F12656 in cohort_manifest.csv."
            )
    missing = sorted(k for k in required if not Path(sources.get(k, "")).is_file())
    if missing:
        raise InputError("Missing linked Parquet sources: " + ", ".join(missing) + ".")
    for p in sources.values():
        if Path(p).is_relative_to(OUTPUT_DIR):
            raise InputError("Keep all linked inputs outside the output directory.")
