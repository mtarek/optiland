"""The GUI's Seidel diagram with chromatic coefficients."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland_gui.analyses import SeidelChromaticDiagram
from optiland_gui.registry import ANALYSIS_REGISTRY
from optiland_gui.services.analysis_plots import capture_analysis_plot


def test_seidel_rows_match_core_and_chromatic_rows_use_the_same_scale():
    optic = CookeTriplet()
    data = SeidelChromaticDiagram(optic).data
    per_surface = data["per_surface"]
    assert per_surface.shape == (7, optic.surfaces.num_surfaces - 2)
    np.testing.assert_allclose(
        per_surface[:5], be.to_numpy(optic.aberrations.seidels_per_surface())
    )
    np.testing.assert_allclose(data["sum"], per_surface.sum(axis=1))
    # Each Seidel coefficient is the same multiple of its transverse aberration
    # as CL is of TAchC and CT of TchC.
    tsc = be.to_numpy(optic.aberrations.TSC())
    scale = per_surface[0] / tsc
    np.testing.assert_allclose(scale, scale[0])
    np.testing.assert_allclose(
        per_surface[5], scale[0] * be.to_numpy(optic.aberrations.TAchC())
    )
    np.testing.assert_allclose(
        per_surface[6], scale[0] * be.to_numpy(optic.aberrations.TchC())
    )


def test_single_wavelength_system_has_no_color_terms():
    optic = CookeTriplet()
    primary = optic.primary_wavelength
    optic.wavelengths.wavelengths = [
        w for w in optic.wavelengths.wavelengths if float(w.value) == primary
    ]
    data = SeidelChromaticDiagram(optic).data
    np.testing.assert_allclose(data["per_surface"][5:], 0.0, atol=1e-12)


def test_diagram_transfers_to_the_gui_with_surface_and_sum_labels():
    figure = Figure()
    FigureCanvasAgg(figure)
    SeidelChromaticDiagram(CookeTriplet()).view(fig_to_plot_on=figure)
    prepared = capture_analysis_plot(figure)
    positions, labels = prepared["axes"][0]["xticks"]
    assert labels == ["1", "2", "3", "4", "5", "6", "Sum"]
    assert len(prepared["axes"][0]["patches"]) == 7 * 7


def test_registry_lists_seidel_and_chromatic_analyses():
    names = {name for _, name, _ in ANALYSIS_REGISTRY}
    assert {
        "Seidel Diagram",
        "Seidel + Chromatic Diagram",
        "Longitudinal Aberration",
        "Chromatic Focal Shift",
        "Lateral Color",
    } <= names
