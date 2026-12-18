from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pytest

from threeML import display_spectrum_model_counts, is_plugin_available
from threeML.io.plotting import post_process_data_plots
from threeML.plugins.SpectrumLike import SpectrumLike
from threeML.utils.binner import NotEnoughData


def test_OGIP_plotting(
    fitted_jl_bn090217206_nai,
    fitted_jl_bn090217206_nai6_nai9_bgo1,
):
    jl, _, _ = fitted_jl_bn090217206_nai

    NaI6 = jl.data_list["NaI6"]

    # OGIP channel plotting

    NaI6.view_count_spectrum(plot_errors=True, show_bad_channels=True)

    NaI6.view_count_spectrum(plot_errors=False, show_bad_channels=True)

    NaI6.view_count_spectrum(plot_errors=True, show_bad_channels=False)

    NaI6.view_count_spectrum(plot_errors=False, show_bad_channels=False)

    plt.close("all")

    _ = display_spectrum_model_counts(jl)

    _ = display_spectrum_model_counts(
        jl,
        data="NaI6",
        model_color="red",
        data_color="blue",
        show_legend=False,
    )

    with pytest.raises(ValueError, match="No supported spectrum datasets selected"):
        display_spectrum_model_counts(jl, data="wrong")

    _ = display_spectrum_model_counts(jl, min_rate=1e-8)

    plt.close("all")

    with pytest.raises(NotEnoughData):
        _ = display_spectrum_model_counts(jl, min_rate=1e8)

    # Load jl object with len(data_list)=3
    jl, _, _ = fitted_jl_bn090217206_nai6_nai9_bgo1

    _ = display_spectrum_model_counts(
        jl,
        data_per_plot=2,
        data_cmap="viridis",
        model_cmap="viridis",
        show_legend=False,
    )

    _ = display_spectrum_model_counts(
        jl,
        data_per_plot=2,
        data_cmap="viridis",
        model_cmap="viridis",
        background_cmap="cool",
        show_background=True,
        source_only=True,
    )

    plt.close("all")


@pytest.mark.parametrize("data_per_plot", [1, 2])
def test_spectrum_dataset_kwargs(monkeypatch, data_per_plot):
    class FermipyPlotPlugin:
        _name = "LAT"

        def display_model(self, *, primary_sources, **kwargs):
            self.primary_sources = primary_sources
            self.plot_kwargs = kwargs

    monkeypatch.setattr(
        post_process_data_plots, "FermipyLike", FermipyPlotPlugin, raising=False
    )
    monkeypatch.setattr(post_process_data_plots, "FermipyLike_flag", True)

    spectrum = Mock(spec=SpectrumLike)
    spectrum._name = "NaI6"
    lat = FermipyPlotPlugin()
    analysis = SimpleNamespace(data_list={"NaI6": spectrum, "LAT": lat})
    result = display_spectrum_model_counts(
        analysis,
        data=("LAT", "NaI6"),
        data_per_plot=data_per_plot,
        show_residuals=False,
        min_rate=1.0,
        model_kwargs={"alpha": 0.5},
        data_kwargs={"markersize": 2},
        figsize=(8, 4),
        dataset_kwargs={
            "NaI6": {"min_rate": 3.0, "model_kwargs": {"linewidth": 2}},
            "LAT": {"primary_sources": ["GRB"]},
        },
    )

    figures = result if data_per_plot == 1 else [result]
    try:
        spectrum_kwargs = spectrum.display_model.call_args.kwargs
        assert lat.primary_sources == ["GRB"]
        assert lat.plot_kwargs["min_rate"] == 1.0
        assert spectrum_kwargs["min_rate"] == 3.0
        assert lat.plot_kwargs["model_kwargs"] == {"alpha": 0.5}
        assert spectrum_kwargs["model_kwargs"] == {"linewidth": 2}
        assert spectrum_kwargs["data_kwargs"] == {"markersize": 2}
        assert lat.plot_kwargs["model_subplot"] is figures[0].axes[0]
        assert spectrum_kwargs["model_subplot"] is figures[-1].axes[0]
        assert tuple(figures[0].get_size_inches()) == (8, 4)
        assert "figsize" not in lat.plot_kwargs
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize(
    "dataset_kwargs, error, message",
    [
        ([], TypeError, "must be a mapping"),
        ({"missing": {}}, ValueError, "Unknown dataset 'missing'"),
        ({"NaI6": []}, TypeError, r"dataset_kwargs\['NaI6'\] must be a mapping"),
        ({"NaI6": {"show_residuals": False}}, ValueError, "Shared options"),
    ],
)
def test_spectrum_rejects_invalid_dataset_kwargs(dataset_kwargs, error, message):
    analysis = SimpleNamespace(data_list={"NaI6": Mock(spec=SpectrumLike)})
    with pytest.raises(error, match=message):
        display_spectrum_model_counts(analysis, dataset_kwargs=dataset_kwargs)


@pytest.mark.skipif(
    not is_plugin_available("FermipyLike"), reason="No Fermipy environment installed"
)
def test_fermipy_dataset_primary_sources(monkeypatch):
    from threeML.plugins.FermipyLike import FermipyLike

    lat = FermipyLike.__new__(FermipyLike)
    lat._name = "LAT"
    lat._likelihood_model = SimpleNamespace(sources={})
    counts = {"GRB": np.array([3.0, 4.0]), "galdiff": np.array([1.0, 2.0])}
    lat._gta = SimpleNamespace(
        energies=np.array([100.0, 200.0, 400.0]),
        like=SimpleNamespace(sourceNames=lambda: list(counts)),
        model_counts_spectrum=lambda name: (counts[name],),
        _roi_data={"counts": np.array([7.0, 8.0])},
    )
    monkeypatch.setattr(lat, "get_observation_duration", lambda: 10.0)
    analysis = SimpleNamespace(data_list={"LAT": lat})

    figure = display_spectrum_model_counts(
        analysis,
        data="LAT",
        dataset_kwargs={
            "LAT": {"primary_sources": ["GRB"], "show_background_sources": False}
        },
    )
    try:
        model_labels = [
            line.get_label()
            for line in figure.axes[0].lines
            if not line.get_label().startswith("_")
        ]
        assert model_labels == ["GRB", "Total Model"]
    finally:
        plt.close(figure)
