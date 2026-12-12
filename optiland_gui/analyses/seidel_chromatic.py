"""Seidel diagram with the first-order chromatic coefficients.

A Zemax-style Seidel diagram: per-surface bars of the Seidel coefficients
SI-SV together with the axial (CL) and lateral (CT) color coefficients, and
their sum over the system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

import optiland.backend as be
from optiland.aberrations.third_order import ThirdOrderAberrations
from optiland.analysis.base import BaseAnalysis

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from optiland.optic import Optic

LABELS = ("SI", "SII", "SIII", "SIV", "SV", "CL", "CT")
DESCRIPTIONS = (
    "spherical",
    "coma",
    "astigmatism",
    "Petzval",
    "distortion",
    "axial color",
    "lateral color",
)


class SeidelChromaticDiagram(BaseAnalysis):
    """Per-surface Seidel (SI-SV) and chromatic (CL, CT) coefficients.

    All seven coefficients are wavefront coefficients in lens units, in
    Welford's convention: each is ``-2 n' u'`` times the matching third- or
    first-order transverse aberration, where ``n'`` and ``u'`` are the image
    space index and marginal-ray slope. SI-SV are those of
    ``optic.aberrations.seidels_per_surface()``. CL and CT come from
    ``TAchC`` and ``TchC``, which difference the shortest and longest of the
    system's wavelengths; with a single wavelength they are zero.

    Args:
        optic (Optic): The optic object to analyze.

    Attributes:
        data (dict): ``"per_surface"``, an array of shape (7, num_surfaces - 2)
            whose columns are surfaces 1 through num_surfaces - 2, and
            ``"sum"``, the seven totals.
    """

    def __init__(self, optic: Optic):
        super().__init__(optic, wavelengths="primary")

    def _generate_data(self):
        aberrations = self.optic.aberrations
        seidels = be.to_numpy(aberrations.seidels_per_surface())
        third_order = ThirdOrderAberrations(self.optic)
        third_order._precalculations()
        factor = float(
            be.to_numpy(-2 * third_order._n[-1] * third_order._ua[-1]).squeeze()
        )
        axial = factor * be.to_numpy(aberrations.TAchC()).reshape(1, -1)
        lateral = factor * be.to_numpy(aberrations.TchC()).reshape(1, -1)
        per_surface = np.vstack([seidels, axial, lateral])
        return {"per_surface": per_surface, "sum": per_surface.sum(axis=1)}

    def view(
        self,
        fig_to_plot_on: Figure | None = None,
        figsize: tuple[float, float] = (10, 5),
        *,
        show: bool = True,
    ) -> tuple[Figure, Axes]:
        """Grouped bars per surface, the last group being the system sum.

        Args:
            fig_to_plot_on (plt.Figure, optional): The figure to plot on.
                If None, a new figure is created.
            figsize (tuple[float, float], optional): Size of a new figure.
            show (bool): If True (default), calls plt.show() for a new figure.

        Returns:
            tuple: The figure and its axes.
        """
        embedded = fig_to_plot_on is not None
        if embedded:
            fig = fig_to_plot_on
            fig.clear()
            ax = fig.add_subplot(111)
        else:
            fig, ax = plt.subplots(figsize=figsize)

        values = np.column_stack([self.data["per_surface"], self.data["sum"]])
        num_groups = values.shape[1]
        positions = np.arange(num_groups)
        width = 0.84 / len(LABELS)
        for k, (label, description) in enumerate(
            zip(LABELS, DESCRIPTIONS, strict=True)
        ):
            offset = (k - (len(LABELS) - 1) / 2) * width
            ax.bar(
                positions + offset,
                values[k],
                width,
                color=f"C{k}",
                zorder=10,
                label=f"{label} ({description})",
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([*map(str, range(1, num_groups)), "Sum"])
        ax.set_xlabel("Surface")
        ax.set_ylabel("Coefficient (lens units)")
        ax.set_title("Seidel Diagram with Chromatic Aberrations")
        ax.axhline(0, color="k", linewidth=0.5, zorder=11)
        ax.legend(bbox_to_anchor=(1.02, 0.5), loc="center left", fontsize="small")
        ax.grid(True, axis="y")
        fig.tight_layout()

        if embedded and hasattr(fig, "canvas"):
            fig.canvas.draw_idle()
        if show and not embedded:
            plt.show()
        return fig, ax
