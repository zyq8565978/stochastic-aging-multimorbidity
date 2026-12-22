"""Generate the study figures from local analysis outputs."""


def run():
    from . import (
        figure1_architecture,
        figure2_turning_points,
        figure3_scarring,
        figure4_interventions,
        supplementary_plots,
    )

    figure1_architecture.build()
    figure2_turning_points.render()
    figure3_scarring.main()
    figure4_interventions.main()
    supplementary_plots.run()
