"""Landmark eligibility, item transitions and longitudinal treatment policies."""


def run():
    """Run all analyses using the same seed schedule for whole-household draws."""
    from . import (
        intervention_estimation,
        intervention_summary,
        physical_validation,
        scarring_dynamics,
        support,
    )
    from .boundary_checks import check_edges
    from .paths import OUT, WORK

    for directory in (WORK, OUT / "tables", OUT / "draws"):
        directory.mkdir(parents=True, exist_ok=True)
    check_edges()
    support.run()
    scarring_dynamics.execute()
    scarring_dynamics.collect()
    physical_validation.main()
    intervention_estimation.run()
    intervention_summary.build()
