"""Run the cohort analyses from locally prepared Parquet files."""

import argparse
import os
import sys

STEPS = ("dynamics", "standardization", "tipping", "scarring_causal", "figures")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Estimate functional dynamics, symptom transitions and intervention contrasts.",
        epilog="No cohort files are distributed. See Data access in README.md for the official portals.",
    )
    p.add_argument(
        "--config", metavar="PATH", help="YAML settings file (default: config.yaml if present)"
    )
    p.add_argument(
        "--data-dir", metavar="PATH", help="Directory containing core/ and cohort_manifest.csv"
    )
    p.add_argument(
        "--output-dir", metavar="PATH", help="Separate local analysis directory (default: outputs)"
    )
    p.add_argument(
        "--stage",
        choices=("all", *STEPS),
        default="all",
        help="Run the complete analysis or one step",
    )
    p.add_argument(
        "--bootstrap-reps", type=int, metavar="N", help="Household bootstrap draws (default: 500)"
    )
    p.add_argument(
        "--seed", type=int, help="Base seed for cohort-specific random streams (default: 260215)"
    )
    return p.parse_args(argv)


def run_step(name):
    if name == "figures":
        from src.visualization import run
    elif name == "scarring_causal":
        from src.scarring_and_causal import run
    elif name == "dynamics":
        from src.stochastic_dynamics import run_dynamics as run
    elif name == "standardization":
        from src.stochastic_dynamics import run_standardization as run
    elif name == "tipping":
        from src.stochastic_dynamics import run_tipping as run
    else:
        raise ValueError("Unknown analysis")
    print(f"Running {name}", flush=True)
    run()


def main(argv=None):
    args = parse_args(argv)
    if not __debug__:
        print("Run with Python assertions enabled.", file=sys.stderr)
        return 2
    from src import config

    try:
        config.configure(
            args.config, args.data_dir, args.output_dir, args.bootstrap_reps, args.seed
        )
        config.preflight(args.stage)
        out = config.OUTPUT_DIR
        for p in (out, out / "cache", out / "draws", out / "tables", out / "figures"):
            p.mkdir(exist_ok=True, parents=True)
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[k] = "1"
        os.environ["MPLCONFIGDIR"] = str(out / "cache" / "matplotlib")
        for name in STEPS if args.stage == "all" else (args.stage,):
            run_step(name)
    except config.InputError as exc:
        print(
            f"{exc} See README.md for the required files and official cohort data portals.",
            file=sys.stderr,
        )
        return 2
    except FileNotFoundError as exc:
        from pathlib import Path

        filename = Path(exc.filename).name if exc.filename else "analysis input"
        print(
            f"Missing {filename}. Check preceding steps and the cohort data portals in README.md.",
            file=sys.stderr,
        )
        return 2
    print("Analysis completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
