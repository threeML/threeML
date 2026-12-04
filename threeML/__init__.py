import logging

# We import matplotlib first, because we need control on the backend
# Indeed, if no DISPLAY variable is set, matplotlib 2.0 crashes (at the moment, 05/26/2017)
import os
import warnings
from importlib import import_module

from ._version import get_versions

__version__ = get_versions()["version"]
del get_versions

_public = {}
_deprecated = {}

# Import everything from astromodels
_astromodels = {
    "Model": ("astromodels.core.model", "Model"),
    "Log_uniform_prior": ("astromodels.functions.priors", "Log_uniform_prior"),
    "Uniform_prior": ("astromodels.functions.priors", "Uniform_prior"),
    "PointSource": ("astromodels.sources", "PointSource"),
    "ExtendedSource": ("astromodels.sources", "ExtendedSource"),
}
_public.update(_astromodels)
_deprecated.update(_astromodels)
_am = import_module("astromodels")

# Determine what astromodels exports
_ast_all = getattr(
    _am,
    "__all__",
    [name for name in dir(_am) if not name.startswith("_")],
)
_exclude = {"__version__", "__author__", "__email__"}
_ast_all = [n for n in _ast_all if n not in _exclude]
try:
    # TODO: this is likely really slow
    _am_pub_dict = getattr(_am, "_public")

    _astromodels_temp = {
        k: (_am_pub_dict[k][0], k)
        for k in _ast_all
        if k not in _astromodels.keys()
        and k in _am_pub_dict.keys()
        and k not in ["functions", "core", "sources", "utils", "xspec"]
        # exclude the subpackages
    }
    _astromodels_temp.update(
        {
            k: ("astromodels", k)
            for k in _ast_all
            if k not in _astromodels.keys() and k not in _am_pub_dict.keys()
        }
    )

except AttributeError:
    _astromodels_temp = {
        k: ("astromodels", k) for k in _ast_all if k not in _astromodels.keys()
    }
log = logging.getLogger(__name__)
from .io.logging import add_startup_warning

if os.environ.get("DISPLAY") is None:
    add_startup_warning(
        log, "no display variable set. using backend for graphics without display (agg)"
    )

_public.update(_astromodels_temp)
_deprecated.update(_astromodels_temp)

_config = {
    k: ("threeML.config", k)
    for k in [
        "get_current_configuration_copy",
        "show_configuration",
        "threeML_config",
    ]
}

_public.update(_config)
_deprecated.update(_config)

_io = {k: ("threeML.io", k) for k in ["setup_logger"]}
_public.update(_io)

_mini = {
    k: ("threeML.minimizer.minimization", k)
    for k in [
        "GlobalMinimization",
        "LocalMinimization",
        "_minimizers",
    ]
}
_public.update(_mini)

from .plugins import _EXPORTS as _plugin_exports
from .plugins import __all__ as _available_plugin_exports

_plugins = {"PluginPrototype": ("threeML.plugin_prototype", "PluginPrototype")}
_plugins.update(
    {name: ("threeML.plugins", name) for name in _plugin_exports if name.endswith("Like")}
)
_public.update(_plugins)
_deprecated.update(_plugins)

_astropy = {"u": ("astropy", "units")}
_public.update(_astropy)
_analysis_results = {
    k: ("threeML.analysis_results", k)
    for k in [
        "convert_fits_analysis_result_to_hdf",
        "load_analysis_results",
        "load_analysis_results_hdf",
    ]
}
_public.update(_analysis_results)

# Import catalogs
_catalogs = {
    k: ("threeML.catalogs", k)
    for k in [
        "FermiGBMBurstCatalog",
        "FermiGBMTriggerCatalog",
        "FermiLATSourceCatalog",
        "FermiLLEBurstCatalog",
        "SwiftGRBCatalog",
    ]
}
_catalogs["FermiPySourceCatalog"] = ("threeML.catalogs.FermiLAT", "FermiPySourceCatalog")
_public.update(_catalogs)
_deprecated.update(_catalogs)

_ios = {
    "activate_logs": ("threeML.io", "activate_logs"),
    "activate_progress_bars": ("threeML.io", "activate_progress_bars"),
    "activate_warnings": ("threeML.io", "activate_warnings"),
    "debug_mode": ("threeML.io", "debug_mode"),
    "loud_mode": ("threeML.io", "loud_mode"),
    "quiet_mode": ("threeML.io", "quiet_mode"),
    "silence_logs": ("threeML.io", "silence_logs"),
    "silence_progress_bars": ("threeML.io", "silence_progress_bars"),
    "silence_warnings": ("threeML.io", "silence_warnings"),
    "toggle_progress_bars": ("threeML.io", "toggle_progress_bars"),
    "update_logging_level": ("threeML.io", "update_logging_level"),
    "plot_tte_lightcurve": (
        "threeML.io.plotting.light_curve_plots",
        "plot_tte_lightcurve",
    ),
    "plot_point_source_spectra": (
        "threeML.io.plotting.model_plot",
        "plot_point_source_spectra",
    ),
    "plot_spectra": ("threeML.io.plotting.model_plot", "plot_spectra"),
    "display_photometry_model_magnitudes": (
        "threeML.io.plotting.post_process_data_plots",
        "display_photometry_model_magnitudes",
    ),
    "display_spectrum_model_counts": (
        "threeML.io.plotting.post_process_data_plots",
        "display_spectrum_model_counts",
    ),
    "interval_to_errors": ("threeML.io.uncertainty_formatter", "interval_to_errors"),
    "get_threeML_style": ("threeML.io", "get_threeML_style"),
    "set_threeML_style": ("threeML.io", "set_threeML_style"),
    "calculate_point_source_flux": (
        "threeML.io.calculate_flux",
        "calculate_point_source_flux",
    ),
}
_public.update(_ios)

_data_builders = {
    "TimeSeriesBuilder": ("threeML.utils.data_builders", "TimeSeriesBuilder"),
    "TransientLATDataBuilder": (
        "threeML.utils.data_builders",
        "TransientLATDataBuilder",
    ),
}
_public.update(_data_builders)
_data_downloaders = {
    "download_LAT_data": ("threeML.utils.data_download.FermiLAT", "download_LAT_data"),
    "download_LLE_trigger_data": (
        "threeML.utils.data_download.FermiLAT",
        "download_LLE_trigger_data",
    ),
    "download_GBM_daily_data": (
        "threeML.utils.data_download.FermiGBM",
        "download_GBM_daily_data",
    ),
    "download_GBM_trigger_data": (
        "threeML.utils.data_download.FermiGBM",
        "download_GBM_trigger_data",
    ),
}
_public.update(_data_downloaders)

_classicMLE = {
    "GoodnessOfFit": ("threeML.classicMLE.goodness_of_fit", "GoodnessOfFit"),
    "JointLikelihood": ("threeML.classicMLE.joint_likelihood", "JointLikelihood"),
    "JointLikelihoodSet": (
        "threeML.classicMLE.joint_likelihood_set",
        "JointLikelihoodSet",
    ),
    "JointLikelihoodSetAnalyzer": (
        "threeML.classicMLE.joint_likelihood_set",
        "JointLikelihoodSetAnalyzer",
    ),
    "LikelihoodRatioTest": (
        "threeML.classicMLE.likelihood_ratio_test",
        "LikelihoodRatioTest",
    ),
}
_public.update(_classicMLE)

_core = {
    "BayesianAnalysis": ("threeML.bayesian", "BayesianAnalysis"),
    "DataList": ("threeML.data_list", "DataList"),
    "parallel_computation": (
        "threeML.parallel.parallel_client",
        "parallel_computation",
    ),
    "step_generator": ("threeML.utils.step_parameter_generator", "step_generator"),
}
_public.update(_core)
# Import GBM  downloader

DEPRECATED_TOPLEVEL = set(_deprecated.keys())

# Optional plugins are exposed by name but excluded from wildcard imports when
# their declared dependencies are missing.
_unavailable_plugins = set(_plugin_exports) - set(_available_plugin_exports)
__all__ = sorted(
    (set(_public) - _unavailable_plugins)
    | {"__version__", "get_available_plugins", "is_plugin_available"}
)


def __getattr__(name: str):
    try:
        mod_name, attr = _public[name]
    except KeyError:
        raise AttributeError(f"module 'threeML' has no attribute {name!r}") from None

    # Emit deprecation for legacy top-level function/prior/template names
    if name in DEPRECATED_TOPLEVEL:
        warnings.warn(
            f"Top-level access 'threeML.{name}' is deprecated; "
            f"use 'from {mod_name} import {attr}' instead.",
            category=DeprecationWarning,
            stacklevel=2,
        )
    try:
        mod = import_module(mod_name)
        val = getattr(mod, attr)
    except ImportError as e:
        raise ImportError(
            f"Cannot access 'threeML.{name}' because '{mod_name}' could not be "
            "imported. This feature may require optional dependencies."
        ) from e
    except AttributeError as e:
        # Defensive: module imported but symbol missing (internal mismatch)
        raise AttributeError(
            f"'threeML.{name}' could not be resolved from '{mod_name}'."
        ) from e

    globals()[name] = val  # cache
    return val


def __dir__():
    return sorted(__all__)


# Check that the number of threads is set to 1 for all multi-thread libraries
# otherwise numpy operations will be way slower than what they could be, since
# we never perform huge numpy operations, we instead perform many of them. In this
# situation, opening threads introduces overhead with no performance gain. This solution
# allows cores to be used for multi-cpu computation with the parallel client

var_to_check = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]

from threeML.config import threeML_config
from threeML.io import apply_startup_settings

log = apply_startup_settings(threeML_config)

for var in var_to_check:
    num_threads = os.environ.get(var)

    if num_threads is not None:
        try:
            num_threads = int(num_threads)

        except ValueError:
            add_startup_warning(
                log,
                "Your env. variable %s is not an integer, which doesn't make sense. Set it to 1 "
                "for optimum performances." % var,
            )

    else:
        add_startup_warning(
            log,
            "Env. variable %s is not set. Please set it to 1 for optimal performances in 3ML"
            % var,
        )


def is_plugin_available(name):
    """Return whether the named plugin and its dependencies can be imported."""
    if name not in _plugin_exports or not name.endswith("Like"):
        return False

    module_name, dependencies = _plugin_exports[name]
    try:
        for dependency in dependencies:
            import_module(dependency)
        module = import_module(module_name, "threeML.plugins")
        plugin = getattr(module, name)
        if name == "FermipyLike":
            # Fermipy and Fermi tools are loaded lazily by this plugin.
            plugin.__new__(plugin, test=True)
    except Exception:
        log.debug("Plugin %s is unavailable", name, exc_info=True)
        return False
    return True


def get_available_plugins():
    """Print the plugins that can be imported in the current environment."""
    print("Available plugins:\n")
    for name, (module_name, _) in _plugin_exports.items():
        if is_plugin_available(name):
            module = import_module(module_name, "threeML.plugins")
            instrument = getattr(module, "__instrument_name", "unknown")
            print(f"{name} for {instrument}")
