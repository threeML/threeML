"""Regression tests for the package's lazy and legacy exports."""

import importlib.util
import subprocess
import sys
import textwrap
import types

import pytest


def run_in_fresh_process(code):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"Subprocess failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.parametrize(
    "imports",
    [
        "from threeML.plugins import XYLike\n"
        "from threeML.plugins.XYLike import XYLike as legacy",
        "from threeML.plugins.XYLike import XYLike as legacy\n"
        "from threeML.plugins import XYLike",
    ],
)
def test_legacy_plugin_import_order(imports):
    run_in_fresh_process(f"""
        import importlib
        {imports.replace(chr(10), chr(10) + '        ')}
        from threeML import XYLike as top_level
        assert XYLike is legacy is top_level
        assert importlib.import_module('threeML.plugins.XYLike').XYLike is XYLike
        """)


def test_legacy_modules_do_not_break_dependent_plugins():
    run_in_fresh_process("""
        from threeML.plugins.OGIPLike import OGIPLike
        from threeML.plugins import SwiftXRTLike, OGIPLike as current
        assert current is OGIPLike
        assert issubclass(SwiftXRTLike, OGIPLike)
        from threeML.plugins.SpectrumLike import NegativeBackground
        from threeML.exceptions.custom_exceptions import NegativeBackground as expected
        assert NegativeBackground is expected
        from threeML.plugins.UnbinnedPoissonLike import EventObservation
        from threeML.plugins import EventObservation as current_observation
        assert EventObservation is current_observation
        from threeML.plugins.experimental.CastroLike import IntervalContainer
        from threeML.plugins.experimental.CastroLike import CastroLike
        from threeML.plugins.experimental import CastroLike as current_castro
        assert current_castro is CastroLike
        assert IntervalContainer.__name__ == 'IntervalContainer'
        """)


def test_plotting_import_keeps_plugin_class_exports():
    run_in_fresh_process("""
        from threeML.plugins import SpectrumLike, PhotometryLike
        from threeML.io.plotting import post_process_data_plots
        from threeML.plugins import SpectrumLike as spectrum
        from threeML.plugins import PhotometryLike as photometry
        assert spectrum is SpectrumLike
        assert photometry is PhotometryLike
        """)


def test_plugin_availability_checks_imports(monkeypatch):
    import threeML

    assert threeML.is_plugin_available("XYLike")
    assert not threeML.is_plugin_available("NotAPlugin")

    monkeypatch.setitem(
        threeML._plugin_exports, "TestLike", (".test_like", ["test_dep"])
    )
    real_import = threeML.import_module
    plugin = type("TestLike", (), {})
    seen = []

    def fake_import(name, package=None):
        seen.append((name, package))
        if name == "test_dep":
            raise ImportError("dependency is installed but cannot load")
        if name == ".test_like":
            return types.SimpleNamespace(TestLike=plugin)
        return real_import(name, package)

    monkeypatch.setattr(threeML, "import_module", fake_import)
    assert not threeML.is_plugin_available("TestLike")
    assert seen == [("test_dep", None)]

    def successful_import(name, package=None):
        if name == "test_dep":
            return types.ModuleType(name)
        if name == ".test_like":
            return types.SimpleNamespace(TestLike=plugin)
        return real_import(name, package)

    monkeypatch.setattr(threeML, "import_module", successful_import)
    assert threeML.is_plugin_available("TestLike")


def test_fermipy_availability_checks_delayed_imports(monkeypatch):
    import threeML

    class FermipyLike:
        def __new__(cls, **kwargs):
            raise ImportError("missing native Fermi dependency")

    monkeypatch.setitem(threeML._plugin_exports, "FermipyLike", (".fake_fermipy", []))
    monkeypatch.setattr(
        threeML,
        "import_module",
        lambda name, package=None: types.SimpleNamespace(FermipyLike=FermipyLike),
    )
    assert not threeML.is_plugin_available("FermipyLike")


def test_top_level_import_preserves_original_import_error(monkeypatch):
    import threeML

    monkeypatch.setitem(
        threeML._public, "MissingTestExport", ("missing_test_module", "item")
    )
    with pytest.raises(ImportError, match="MissingTestExport") as exc:
        threeML.MissingTestExport
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
    assert exc.value.__cause__.name == "missing_test_module"


def test_downloader_and_minimizer_exports():
    from threeML.minimizer import _EXPORTS
    from threeML.utils.data_download import (
        download_GBM_daily_data,
        download_GBM_trigger_data,
        download_LAT_data,
        download_LLE_trigger_data,
    )
    from threeML.utils.data_download.FermiGBM import (
        download_GBM_daily_data as daily,
        download_GBM_trigger_data as trigger,
    )
    from threeML.utils.data_download.FermiLAT import (
        download_LAT_data as lat,
        download_LLE_trigger_data as lle,
    )

    assert (download_GBM_daily_data, download_GBM_trigger_data) == (daily, trigger)
    assert (download_LAT_data, download_LLE_trigger_data) == (lat, lle)
    assert _EXPORTS["ROOTMinimizer"] == (".ROOT_minimizer", ["ROOT"])
    assert importlib.util.find_spec("threeML.minimizer.ROOT_minimizer") is not None
    assert _EXPORTS["PAGMOMinimizer"][1] == ["pygmo"]


def test_lat_builder_with_fermi_dependencies():
    run_in_fresh_process("""
        import sys
        import types
        import threeML

        gtburst = types.ModuleType('GtBurst')
        gtburst.__path__ = []
        gtburst.IRFS = types.SimpleNamespace(IRFS={'test': object()})
        sys.modules['GtBurst'] = gtburst

        config = types.ModuleType('GtBurst.Configuration')
        config.Configuration = type('Configuration', (), {})
        sys.modules[config.__name__] = config

        factory = types.ModuleType('GtBurst.FuncFactory')
        factory.Spectra = type('Spectra', (), {})
        sys.modules[factory.__name__] = factory

        plugin = types.ModuleType('threeML.plugins.fermilat_like')
        plugin.FermiLATLike = type('FermiLATLike', (), {})
        sys.modules[plugin.__name__] = plugin

        from threeML.utils.data_builders.fermi import lat_transient_builder as builder
        assert builder.has_fermitools
        assert builder.FermiLATLike is plugin.FermiLATLike
        """)


def test_top_level_wildcard_import():
    run_in_fresh_process("""
        import warnings
        warnings.simplefilter('ignore', DeprecationWarning)
        from threeML import *
        from threeML.plugins import XYLike as current
        assert XYLike is current
        assert is_plugin_available('XYLike')
        assert callable(get_available_plugins)
        """)


def test_polpy_integration_uses_polpy_not_polarpy():
    run_in_fresh_process("""
        import sys
        import types
        polpy = types.ModuleType('polpy')
        polpy.__path__ = []
        sys.modules['polpy'] = polpy
        for module_name, class_name in [
            ('poldata', 'PolData'),
            ('polresponse', 'PolResponse'),
            ('polarizationlike', 'PolarizationLike'),
        ]:
            module = types.ModuleType('polpy.' + module_name)
            setattr(module, class_name, type(class_name, (), {}))
            sys.modules[module.__name__] = module
        from threeML.utils.data_builders import time_series_builder as builder
        assert builder.has_polpy
        assert builder.PolData is sys.modules['polpy.poldata'].PolData
        assert builder.PolResponse is sys.modules['polpy.polresponse'].PolResponse
        expected = sys.modules['polpy.polarizationlike'].PolarizationLike
        assert builder.PolarizationLike is expected
        """)
