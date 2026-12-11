import os
from builtins import range
from types import SimpleNamespace

import astropy.io.fits as fits
import numpy as np
import pytest

from threeML.io.file_utils import within_directory
from threeML.plugins.DispersionSpectrumLike import DispersionSpectrumLike
from threeML.plugins.OGIPLike import OGIPLike
from threeML.utils.data_builders import time_series_builder as tsb_module
from threeML.utils.data_builders.time_series_builder import TimeSeriesBuilder
from threeML.utils.polarization.binned_polarization import BinnedModulationCurve
from threeML.utils.time_interval import TimeIntervalSet
from threeML.utils.time_series.event_list import EventList, EventListWithDeadTime

from .conftest import get_test_datasets_directory

datasets_directory = get_test_datasets_directory()


def test_event_list_constructor():
    dummy_times = np.linspace(0, 10, 10)
    dummy_energy = np.zeros_like(dummy_times)
    start = 0
    stop = 10

    evt_list = EventList(
        arrival_times=dummy_times,
        measurement=dummy_energy,
        n_channels=1,
        start_time=start,
        stop_time=stop,
    )

    # should only have 10 events

    assert evt_list.n_events == 10

    with pytest.raises(RuntimeError):
        evt_list.bins

    with pytest.raises(AttributeError):
        evt_list.text_bins

    assert evt_list.bkg_intervals is None

    with pytest.raises(AttributeError):
        evt_list.tmax_list

    with pytest.raises(AttributeError):
        evt_list.tmin_list

    assert evt_list.polynomials is None

    assert evt_list._instrument == "UNKNOWN"

    assert evt_list._mission == "UNKNOWN"


def test_unbinned_fit(event_time_series):
    start, stop = 0, 50

    arrival_times = event_time_series

    print(len(event_time_series))

    evt_list = EventListWithDeadTime(
        arrival_times=arrival_times,
        measurement=np.zeros_like(arrival_times),
        n_channels=1,
        start_time=arrival_times[0],
        stop_time=arrival_times[-1],
        dead_time=np.zeros_like(arrival_times),
    )

    evt_list.set_background_interval(
        "%f-%f" % (start + 1, stop - 1), unbinned=True, bayes=False
    )

    results = evt_list.get_poly_info()["coefficients"]

    print(results)

    evt_list.set_active_time_intervals("0-10")

    assert evt_list.time_intervals == TimeIntervalSet.from_list_of_edges([0, 10])

    print(evt_list._poly_counts)

    assert evt_list._poly_counts.sum() > 0

    evt_list.__repr__()


def test_binned_fit(event_time_series):
    start, stop = 0, 50

    arrival_times = event_time_series

    evt_list = EventListWithDeadTime(
        arrival_times=arrival_times,
        measurement=np.zeros_like(arrival_times),
        n_channels=1,
        start_time=arrival_times[0],
        stop_time=arrival_times[-1],
        dead_time=np.zeros_like(arrival_times),
    )

    evt_list.set_background_interval("%f-%f" % (start + 1, stop - 1), unbinned=False)

    evt_list.set_active_time_intervals("0-1")

    _ = evt_list.get_poly_info()["coefficients"]

    assert evt_list.time_intervals == TimeIntervalSet.from_list_of_edges([0, 1])

    assert evt_list._poly_counts.sum() > 0

    evt_list.__repr__()


def test_no_poly_fit(event_time_series):
    start, stop = 0, 50

    arrival_times = event_time_series

    evt_list = EventListWithDeadTime(
        arrival_times=arrival_times,
        measurement=np.zeros_like(arrival_times),
        n_channels=1,
        start_time=arrival_times[0],
        stop_time=arrival_times[-1],
        dead_time=np.zeros_like(arrival_times),
    )

    evt_list.set_background_interval(
        "%f-%f" % (start + 1, stop - 1), unbinned=False, fit_poly=False
    )

    evt_list.set_active_time_intervals("0-1")

    # no polys should be calculated and saved

    assert evt_list.polynomials is None

    # but the time selection should be set
    assert evt_list.bkg_intervals[0].start_time == start + 1
    assert evt_list.bkg_intervals[0].stop_time == stop - 1

    # Now with poly fit
    evt_list.set_background_interval("%f-%f" % (start + 1, stop - 1), unbinned=False)

    _ = evt_list.get_poly_info()["coefficients"]

    assert evt_list.time_intervals == TimeIntervalSet.from_list_of_edges([0, 1])

    assert evt_list._poly_counts.sum() > 0

    # again without poly fit. Make sure the poly info is deleted
    evt_list.set_background_interval(
        "%f-%f" % (start + 1, stop - 1), unbinned=False, fit_poly=False
    )

    assert evt_list.polynomials is None

    assert evt_list.bkg_intervals[0].start_time == start + 1
    assert evt_list.bkg_intervals[0].stop_time == stop - 1

    evt_list.__repr__()


def test_deprecation(event_time_series):
    # this tests the old set_polynomial_fit_interval function and makes sure
    # the deprecation warning is raised. Must be removed when we remove this
    # function.

    start, stop = 0, 50

    arrival_times = event_time_series

    evt_list = EventListWithDeadTime(
        arrival_times=arrival_times,
        measurement=np.zeros_like(arrival_times),
        n_channels=1,
        start_time=arrival_times[0],
        stop_time=arrival_times[-1],
        dead_time=np.zeros_like(arrival_times),
    )
    with pytest.deprecated_call():
        evt_list.set_polynomial_fit_interval(
            "%f-%f" % (start + 1, stop - 1), unbinned=False
        )

    evt_list.set_active_time_intervals("0-1")

    _ = evt_list.get_poly_info()["coefficients"]

    assert evt_list.time_intervals == TimeIntervalSet.from_list_of_edges([0, 1])

    assert evt_list._poly_counts.sum() > 0

    evt_list.__repr__()


def test_read_gbm_cspec():
    with within_directory(datasets_directory):
        data_dir = os.path.join("gbm", "bn080916009")

        nai3 = TimeSeriesBuilder.from_gbm_cspec_or_ctime(
            "NAI3",
            os.path.join(data_dir, "glg_cspec_n3_bn080916009_v01.pha"),
            rsp_file=os.path.join(data_dir, "glg_cspec_n3_bn080916009_v00.rsp2"),
            poly_order=1,
        )

        nai3.set_active_time_interval("0-1")

        assert not nai3.time_series.poly_fit_exists

        assert nai3.time_series.binned_spectrum_set.n_channels > 0

        nai3.set_background_interval("-20--10", "100-200")

        assert nai3.time_series.poly_fit_exists

        speclike = nai3.to_spectrumlike()

        assert isinstance(speclike, DispersionSpectrumLike)

        assert not speclike.background_spectrum.is_poisson

        speclike = nai3.to_spectrumlike(extract_measured_background=True)

        assert isinstance(speclike, DispersionSpectrumLike)

        assert speclike.background_spectrum.is_poisson

        nai3.write_pha_from_binner("test_from_nai3", start=0, stop=2, overwrite=True)


def test_read_gbm_tte():
    with within_directory(datasets_directory):
        data_dir = os.path.join("gbm", "bn080916009")

        nai3 = TimeSeriesBuilder.from_gbm_tte(
            "NAI3",
            os.path.join(data_dir, "glg_tte_n3_bn080916009_v01.fit.gz"),
            rsp_file=os.path.join(data_dir, "glg_cspec_n3_bn080916009_v00.rsp2"),
            poly_order=-1,
        )

        nai3.set_active_time_interval("0-1")
        nai3.set_background_interval("-20--10", "100-200", unbinned=False)

        speclike = nai3.to_spectrumlike()

        assert isinstance(speclike, DispersionSpectrumLike)

        assert not speclike.background_spectrum.is_poisson

        speclike = nai3.to_spectrumlike(extract_measured_background=True)

        assert isinstance(speclike, DispersionSpectrumLike)

        assert speclike.background_spectrum.is_poisson

        # test binning

        # should not have bins yet

        with pytest.raises(RuntimeError):
            nai3.bins

        # First catch the errors

        # This is without specifying the correct options name

        with pytest.raises(RuntimeError):
            nai3.create_time_bins(start=0, stop=10, method="constant")

        with pytest.raises(RuntimeError):
            nai3.create_time_bins(start=0, stop=10, method="significance")

        with pytest.raises(RuntimeError):
            nai3.create_time_bins(start=0, stop=10, method="constant", p0=0.1)

        with pytest.raises(RuntimeError):
            nai3.create_time_bins(start=0, stop=10, method="significance", dt=1)

        # now incorrect options

        with pytest.raises(RuntimeError):
            nai3.create_time_bins(start=0, stop=10, method="not_a_method")

        # Now test values

        nai3.create_time_bins(start=0, stop=10, method="constant", dt=1)

        assert len(nai3.bins) == 10

        assert nai3.bins.argsort() == list(range(len(nai3.bins)))

        nai3.create_time_bins(start=0, stop=10, method="bayesblocks", p0=0.1)

        assert nai3.bins.argsort() == list(range(len(nai3.bins)))

        assert len(nai3.bins) == 5

        nai3.create_time_bins(start=0, stop=10, method="significance", sigma=40)

        assert nai3.bins.argsort() == list(range(len(nai3.bins)))

        assert len(nai3.bins) == 5

        nai3.view_lightcurve(
            start=-10, stop=10, dt=1, use_echans_start=1, use_echans_stop=4
        )

        with pytest.raises(AssertionError):
            nai3.view_lightcurve(
                start=-10, stop=10, dt=1, use_echans_start=1.2, use_echans_stop=4
            )

        with pytest.raises(AssertionError):
            nai3.view_lightcurve(
                start=-10, stop=10, dt=1, use_echans_start=4, use_echans_stop=2
            )

        with pytest.raises(AssertionError):
            nai3.view_lightcurve(
                start=-10, stop=10, dt=1, use_echans_start=0, use_echans_stop=200
            )

        nai3.view_lightcurve(use_binner=True)

        nai3.write_pha_from_binner(
            "test_from_nai3", overwrite=True, force_rsp_write=True
        )


def test_reading_of_written_pha():
    with within_directory(datasets_directory):
        # check the number of items written

        with fits.open("test_from_nai3.rsp") as f:
            # 2 ext + 5 rsp ext
            assert len(f) == 7

        # make sure we can read spectrum number

        _ = OGIPLike("test", observation="test_from_nai3.pha", spectrum_number=1)
        _ = OGIPLike("test", observation="test_from_nai3.pha", spectrum_number=2)

        os.remove("test_from_nai3.pha")


def test_read_lle():
    with within_directory(datasets_directory):
        data_dir = "lat"

        lle = TimeSeriesBuilder.from_lat_lle(
            "lle",
            os.path.join(data_dir, "gll_lle_bn080916009_v10.fit"),
            os.path.join(data_dir, "gll_pt_bn080916009_v10.fit"),
            rsp_file=os.path.join(data_dir, "gll_cspec_bn080916009_v10.rsp"),
            poly_order=-1,
        )

        lle.view_lightcurve()

        lle.set_active_time_interval("0-10")

        lle.set_background_interval("-150-0", "100-250", unbinned=False)

        speclike = lle.to_spectrumlike()

        assert isinstance(speclike, DispersionSpectrumLike)

        # will test background with lle data

        old_coefficients, old_errors = lle.get_background_parameters()

        old_tmin_list = lle._time_series.bkg_intervals

        lle.save_background("temp_lle", overwrite=True)

        lle = TimeSeriesBuilder.from_lat_lle(
            "lle",
            os.path.join(data_dir, "gll_lle_bn080916009_v10.fit"),
            os.path.join(data_dir, "gll_pt_bn080916009_v10.fit"),
            rsp_file=os.path.join(data_dir, "gll_cspec_bn080916009_v10.rsp"),
            restore_background="temp_lle.h5",
        )

        new_coefficients, new_errors = lle.get_background_parameters()

        new_tmin_list = lle._time_series.bkg_intervals

        assert new_coefficients == old_coefficients

        assert new_errors == old_errors

        assert old_tmin_list == new_tmin_list


# ---------------------------------------------------------------------------
# to_polarizationlike: time-integrated and time-dependent plugin creation.
# The polpy classes are replaced with fakes, so no FITS files are needed.
# ---------------------------------------------------------------------------

requires_polpy = pytest.mark.skipif(
    not tsb_module.has_polpy, reason="polpy is not installed"
)


class _FakePolResponse:
    instances = []

    def __init__(self, path, pa_offset):
        self.path = path
        self.pa_offset = pa_offset
        _FakePolResponse.instances.append(self)


class _FakePolarizationLike:
    instances = []

    def __init__(self, name, observation, background, response, verbose):
        self.name = name
        self.observation = observation
        self.background = background
        self.response = response
        self.verbose = verbose
        _FakePolarizationLike.instances.append(self)


@pytest.fixture
def fake_polpy(monkeypatch):
    _FakePolResponse.instances = []
    _FakePolarizationLike.instances = []
    monkeypatch.setattr(tsb_module, "PolResponse", _FakePolResponse)
    monkeypatch.setattr(tsb_module, "PolarizationLike", _FakePolarizationLike)
    return SimpleNamespace(
        responses=_FakePolResponse.instances, plugins=_FakePolarizationLike.instances
    )


def _make_pol_builder(n_bins=3, background=object()):
    builder = TimeSeriesBuilder.__new__(TimeSeriesBuilder)
    builder._container_type = BinnedModulationCurve
    builder._name = "grb"
    builder._response = "polar_response.rsp"
    builder._pa_offset = 0.0
    builder._pol_response = None
    builder._verbose = True
    builder._active_interval = None
    builder._observed_spectrum = object()
    builder._background_spectrum = background
    builder._measured_background_spectrum = None
    builder._time_series = SimpleNamespace(
        bins=[
            SimpleNamespace(to_string=lambda i=i: f"{i}-{i + 1}") for i in range(n_bins)
        ]
    )

    def set_active_time_interval(*args):
        builder._active_interval = args
        # mimic the real builder: each interval has its own observed spectrum
        # and background
        builder._background_spectrum = ("bkg", args)
        builder._observed_spectrum = ("obs", args)

    builder.set_active_time_interval = set_active_time_interval

    return builder


@requires_polpy
def test_to_polarizationlike_from_bins_returns_one_plugin_per_interval(fake_polpy):
    builder = _make_pol_builder(n_bins=3)

    plugins = builder.to_polarizationlike(from_bins=True)

    assert [pl.name for pl in plugins] == [
        "grb_interval0",
        "grb_interval1",
        "grb_interval2",
    ]

    # the response is built once, cached, and shared by all plugins
    assert len(fake_polpy.responses) == 1
    assert all(pl.response is fake_polpy.responses[0] for pl in plugins)
    assert builder._pol_response is fake_polpy.responses[0]

    # the path stored in the builder is not overwritten
    assert builder._response == "polar_response.rsp"

    # verbosity and active interval are restored after the loop
    assert builder._verbose is True
    assert builder._active_interval is None


@requires_polpy
def test_to_polarizationlike_from_bins_uses_per_interval_background(fake_polpy):
    builder = _make_pol_builder(n_bins=3)

    plugins = builder.to_polarizationlike(from_bins=True)

    assert [pl.background for pl in plugins] == [
        ("bkg", (f"{i}-{i + 1}",)) for i in range(3)
    ]
    assert [pl.observation for pl in plugins] == [
        ("obs", (f"{i}-{i + 1}",)) for i in range(3)
    ]


@requires_polpy
@pytest.mark.parametrize("from_bins", [False, True])
def test_to_polarizationlike_without_background_raises(fake_polpy, from_bins):
    builder = _make_pol_builder(background=None)

    with pytest.raises(RuntimeError, match="No background is available"):
        builder.to_polarizationlike(from_bins=from_bins)

    assert fake_polpy.plugins == []


@requires_polpy
def test_to_polarizationlike_from_bins_restores_state_on_error(
    fake_polpy, monkeypatch
):
    builder = _make_pol_builder(n_bins=3)

    class _FailingPolarizationLike(_FakePolarizationLike):
        def __init__(self, *args, **kwargs):
            if _FakePolarizationLike.instances:
                raise ValueError("boom")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(tsb_module, "PolarizationLike", _FailingPolarizationLike)

    with pytest.raises(ValueError, match="boom"):
        builder.to_polarizationlike(from_bins=True)

    # the finally block must restore the state even though the loop failed
    assert builder._verbose is True
    assert builder._active_interval is None
