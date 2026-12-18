from contextlib import nullcontext

import pytest
import requests

from threeML.catalogs.FermiGBM import FermiGBMBurstCatalog
from threeML.catalogs.FermiLAT import (
    FermiLATSourceCatalog,
    FermiPySourceCatalog,
    have_fermipy,
    fermipy_catalogs,
)
from threeML.catalogs.FermiLLE import FermiLLEBurstCatalog
from threeML.catalogs.Swift import SwiftGRBCatalog
from threeML.io.get_heasarc_table_as_pandas import get_heasarc_table_as_pandas
from threeML.io.network import internet_connection_is_active
from astropy.table import Table
from astropy.coordinates.name_resolve import NameResolveError
from astropy.coordinates import SkyCoord

skip_if_internet_is_not_available = pytest.mark.skipif(
    not internet_connection_is_active(), reason="No active internet connection"
)
skip_if_fermipy_is_not_installed = pytest.mark.skipif(
    not have_fermipy, reason="No fermipy installed"
)


def test_heasarc_cache_keeps_table_after_interrupted_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    cache = tmp_path / ".threeML" / ".cache"
    cache.mkdir(parents=True)
    table_path = cache / "test_votable.xml"
    Table({"name": ["source"], "flux": [42]}).write(table_path, format="votable")
    original_table = table_path.read_bytes()

    def interrupted_content(chunk_size):
        yield b"incomplete table"
        raise requests.exceptions.ChunkedEncodingError

    def get(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.iter_content = interrupted_content
        return nullcontext(response)

    monkeypatch.setattr(requests.Session, "get", get)
    result = get_heasarc_table_as_pandas("test", update=True)

    assert result.loc["source", "flux"] == 42
    assert table_path.read_bytes() == original_table
    assert list(cache.iterdir()) == [table_path]


# @pytest.mark.xfail
@skip_if_internet_is_not_available
def test_gbm_catalog():
    gbm_catalog = FermiGBMBurstCatalog()

    _ = gbm_catalog.cone_search(0.0, 0.0, 300.0)

    assert gbm_catalog.ra_center == 0.0
    assert gbm_catalog.dec_center == 0.0
    try:
        gbm_catalog.search_around_source("Crab", 5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")
    try:
        crab = SkyCoord.from_name("Crab")
        gbm_catalog.search_around_source(crab, 5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")
    try:
        with pytest.warns(DeprecationWarning):
            gbm_catalog.search_around_source(source_name="Crab", radius=5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    models = ["band", "comp", "plaw", "sbpl"]
    intervals = ["peak", "fluence"]

    for model in models:
        for interval in intervals:
            _ = gbm_catalog.get_model(model=model, interval=interval)

    gbm_catalog.query("t90 >2")

    # test model building assertions

    with pytest.raises(AssertionError):
        _ = gbm_catalog.get_model(model="not_a_model")

    with pytest.raises(AssertionError):
        _ = gbm_catalog.get_model(interval="not_an_interval")

    _ = gbm_catalog.query_sources("GRB080916009")


@skip_if_internet_is_not_available
def test_LAT_catalog():
    lat_catalog = FermiLATSourceCatalog()
    try:
        ra, dec, table1 = lat_catalog.search_around_source("Crab", 1.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    table2 = lat_catalog.cone_search(ra, dec, 1.0)

    assert len(table1) == len(table2)

    assert lat_catalog.ra_center == ra
    assert lat_catalog.dec_center == dec


@skip_if_internet_is_not_available
def test_LLE_catalog():
    lle_catalog = FermiLLEBurstCatalog()

    _ = lle_catalog.cone_search(0.0, 0.0, 300.0)

    assert lle_catalog.ra_center == 0.0
    assert lle_catalog.dec_center == 0.0
    try:
        lle_catalog.search_around_source("Crab", 5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    _ = lle_catalog.query_sources("GRB080916009")

    _ = lle_catalog.query('trigger_type == "GRB"')


@skip_if_fermipy_is_not_installed
def test_fermipy_catalog():
    for catalog_name in fermipy_catalogs:
        if catalog_name == "FL16Y":
            continue  # this catalog has not been released yet by fermipy

        fp_catalog = FermiPySourceCatalog(catalog_name)
        _ = fp_catalog.cone_search(0.0, 0.0, 300.0)

        assert fp_catalog.ra_center == 0.0
        assert fp_catalog.dec_center == 0.0

        try:
            ra, dec, tab = fp_catalog.search_around_source("Crab", 5.0)
        except NameResolveError:
            pytest.skip(reason="Connection to Sesame failed")

        assert isinstance(tab, Table)


@skip_if_internet_is_not_available
def test_swift_catalog():
    swift_catalog = SwiftGRBCatalog()

    _ = swift_catalog.cone_search(0.0, 0.0, 15.0)

    _ = swift_catalog.get_other_instrument_information()

    _ = swift_catalog.get_other_observation_information()

    assert swift_catalog.ra_center == 0.0
    assert swift_catalog.dec_center == 0.0

    _ = swift_catalog.query("bat_t90 > 2")

    _ = swift_catalog.query_sources("GRB 050525A")

    for mission in swift_catalog.other_observing_instruments:
        _ = swift_catalog.query_other_observing_instruments(mission)

    with pytest.raises(AssertionError):
        _ = swift_catalog.query_other_observing_instruments("not_a_mission")

    _ = swift_catalog.get_other_instrument_information()

    _ = swift_catalog.get_other_observation_information()

    _ = swift_catalog.get_redshift()


@skip_if_internet_is_not_available
def test_old_fermi_module():
    from threeML.catalogs.Fermi import (
        FermiGBMBurstCatalog as GBMBC,
        FermiGBMTriggerCatalog as GBMTC,
        FermiLATSourceCatalog as LATSC,
        FermiPySourceCatalog as FPYSC,
        FermiLLEBurstCatalog as LLEPC,
        ModelFrom3FGL as MF3FGL,
    )

    lle_catalog = LLEPC()

    _ = lle_catalog.cone_search(0.0, 0.0, 300.0)

    assert lle_catalog.ra_center == 0.0
    assert lle_catalog.dec_center == 0.0
    try:
        lle_catalog.search_around_source("Crab", 5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    _ = lle_catalog.query_sources("GRB080916009")

    _ = lle_catalog.query('trigger_type == "GRB"')

    lat_catalog = LATSC()
    try:
        ra, dec, table1 = lat_catalog.search_around_source("Crab", 1.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    table2 = lat_catalog.cone_search(ra, dec, 1.0)

    assert len(table1) == len(table2)

    assert lat_catalog.ra_center == ra
    assert lat_catalog.dec_center == dec

    gbm_catalog = GBMBC()

    _ = gbm_catalog.cone_search(0.0, 0.0, 300.0)

    assert gbm_catalog.ra_center == 0.0
    assert gbm_catalog.dec_center == 0.0
    try:
        gbm_catalog.search_around_source("Crab", 5.0)
    except NameResolveError:
        pytest.skip(reason="Connection to Sesame failed")

    models = ["band", "comp", "plaw", "sbpl"]
    intervals = ["peak", "fluence"]

    for model in models:
        for interval in intervals:
            _ = gbm_catalog.get_model(model=model, interval=interval)

    gbm_catalog.query("t90 >2")

    # test model building assertions

    with pytest.raises(AssertionError):
        _ = gbm_catalog.get_model(model="not_a_model")

    with pytest.raises(AssertionError):
        _ = gbm_catalog.get_model(interval="not_an_interval")

    _ = gbm_catalog.query_sources(
        "GRB220627890"
    )  # this one failed in https://github.com/threeML/threeML/issues/624
