import matplotlib.pyplot as plt
import numpy as np
import pytest
import speclite.filters as spec_filters
from matplotlib import colormaps

from threeML.classicMLE.joint_likelihood import JointLikelihood
from threeML.io.plotting.post_process_data_plots import (
    display_photometry_model_magnitudes,
)
from threeML.plugins.PhotometryLike import PhotometryLike
from threeML.utils.photometry.filter_set import FilterSet, NotASpeclikeFilter


def test_filter_set():
    sf = spec_filters.load_filters("bessell-*")

    _ = FilterSet(sf)

    # sf = spec_filters.load_filter('bessell-r')

    # fs2 = FilterSet(sf)

    with pytest.raises(NotASpeclikeFilter):
        _ = FilterSet("a")


def test_constructor(grond_plugin):
    assert not grond_plugin.is_poisson

    grond_plugin.display_filters()

    assert grond_plugin._mask.sum() == 7

    grond_plugin.band_g.on = False

    assert grond_plugin._mask.sum() == 6

    grond_plugin.band_g.on = True

    assert grond_plugin._mask.sum() == 7

    grond_plugin.band_g.off = True

    assert grond_plugin._mask.sum() == 6

    grond_plugin.band_g.off = False

    assert grond_plugin._mask.sum() == 7


def test_fit(photometry_data_model):
    model, datalist = photometry_data_model

    jl = JointLikelihood(model, datalist)

    jl.fit()

    _ = display_photometry_model_magnitudes(jl)

    np.testing.assert_allclose(
        [
            model.grb.spectrum.main.Powerlaw.K.value,
            model.grb.spectrum.main.Powerlaw.index.value,
        ],
        [0.00296, -1.505936],
        rtol=1e-3,
    )


def test_photometry_dataset_kwargs(
    photometry_data_model, threeML_filter_library, photo_obs
):
    model, datalist = photometry_data_model
    datalist.insert(
        PhotometryLike(
            "second",
            filters=threeML_filter_library.LaSilla.GROND,
            observation=photo_obs,
        )
    )
    analysis = JointLikelihood(model, datalist)

    plot = display_photometry_model_magnitudes(
        analysis,
        show_residuals=False,
        figsize=(8, 4),
        data_cmap="viridis",
        model_kwargs={"color": "blue"},
        dataset_kwargs={
            "GROND": {
                "model_label": "First model",
                "model_kwargs": {"color": "red"},
                "show_data": False,
            },
            "second": {"model_label": "Second model"},
        },
    )

    try:
        ax = plot.data_axis
        lines = {line.get_label(): line for line in ax.lines}
        assert lines["First model"].get_color() == "red"
        assert lines["Second model"].get_color() == "blue"
        assert [container.get_label() for container in ax.containers] == ["second"]
        np.testing.assert_allclose(
            ax.containers[0].lines[0].get_color(), colormaps["viridis"](255)
        )
        assert ax.yaxis_inverted()
        assert tuple(plot.figure.get_size_inches()) == (8, 4)
    finally:
        plt.close(plot.figure)


def test_photometry_rejects_invalid_plot_options(photometry_data_model):
    model, datalist = photometry_data_model
    analysis = JointLikelihood(model, datalist)

    with pytest.raises(ValueError, match="No supported photometry datasets selected"):
        display_photometry_model_magnitudes(analysis, data="missing")

    with pytest.raises(ValueError, match="Photometry does not support ratio_residuals"):
        display_photometry_model_magnitudes(analysis, ratio_residuals=True)

    with pytest.raises(ValueError, match="Photometry does not support ratio_residuals"):
        datalist["GROND"].plot(ratio_residuals=True)
