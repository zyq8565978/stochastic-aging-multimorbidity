"""Sensitivity, calibration and boundary plots based on the same local estimates."""

import json
from src.config import OUTPUT_DIR


def render_diagnostics(results):
    from . import (
        calibration,
        cognitive_thresholds,
        external_validation,
        phenotype_sensitivity,
        projection,
    )

    for module in (
        calibration,
        cognitive_thresholds,
        external_validation,
        phenotype_sensitivity,
        projection,
    ):
        module.render(results)


def render_tipping(results):
    from .boundary_plots import render

    render(results)


def run():
    """Render the requested diagnostics using the corresponding local aggregates."""
    (OUTPUT_DIR / "figures_supp").mkdir(parents=True, exist_ok=True)
    for stem, plot in [("dynamics", render_diagnostics), ("tipping", render_tipping)]:
        path = OUTPUT_DIR / (stem + ".json")
        if path.is_file():
            with path.open(encoding="utf-8-sig") as stream:
                plot(json.load(stream))
