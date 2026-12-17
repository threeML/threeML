from collections.abc import Mapping
from importlib.util import find_spec
import logging

import matplotlib.pyplot as plt

import threeML.plugins.PhotometryLike as photolike
import threeML.plugins.SpectrumLike as speclike
from threeML.config.config import threeML_config
from threeML.config.plotting_structure import BinnedSpectrumPlot
from threeML.exceptions.custom_exceptions import custom_warnings
from threeML.io.package_data import get_path_of_data_file
from threeML.io.plotting.cmap_cycle import cmap_intervals
from threeML.io.plotting.data_residual_plot import ResidualPlot

try:
    from threeML.plugins.FermiLATLike import FermiLATLike

    FermiLATLike_flag = True
except Exception:
    FermiLATLike_flag = False

try:
    from threeML.plugins.FermipyLike import FermipyLike

    FermipyLike_flag = True
except Exception:
    FermipyLike_flag = False
has_GammapyLike = False
if find_spec("gammapy_plugin") is not None:
    has_GammapyLike = True


if threeML_config.plotting.use_threeml_style:
    plt.style.use(str(get_path_of_data_file("threeml.mplstyle")))

log = logging.getLogger(__name__)

# This file contains plots which are plotted in data space after a model has been
# assigned to the plugin.

NO_REBIN = 1e-99


def _validate_dataset_kwargs(dataset_kwargs, data_list):
    if dataset_kwargs is None:
        return {}
    if not isinstance(dataset_kwargs, Mapping):
        raise TypeError(
            "dataset_kwargs must be a mapping from dataset names to options"
        )

    shared_options = {
        "data_per_plot",
        "model_subplot",
        "ratio_residuals",
        "show_legend",
        "show_residuals",
    }
    data_names = set(data_list.keys())
    for name, options in dataset_kwargs.items():
        if name not in data_names:
            raise ValueError(f"Unknown dataset {name!r} in dataset_kwargs")
        if not isinstance(options, Mapping):
            raise TypeError(f"dataset_kwargs[{name!r}] must be a mapping")
        if any(not isinstance(option, str) for option in options):
            raise TypeError(f"dataset_kwargs[{name!r}] must use string option names")
        reserved = shared_options.intersection(options)
        if reserved:
            names = ", ".join(sorted(reserved))
            raise ValueError(
                f"Shared options in dataset_kwargs[{name!r}]: {names}. "
                "Pass them to the plotting function directly."
            )

    return dataset_kwargs


def display_spectrum_model_counts(analysis, data=(), *, dataset_kwargs=None, **kwargs):
    """Display the fitted model count spectrum of one or more Spectrum plugins.

    NOTE: all parameters passed as keyword arguments that are not in the list below,
    will be passed as keyword arguments to the plt.subplots() constructor. So for
    example, you can specify the size of the figure using figsize = (20,10)

    :param analysis: Fitted analysis containing the datasets to plot.
    :param data: Dataset names to plot. Defaults to all supported datasets.
    :param dataset_kwargs: Mapping from dataset names to keyword arguments for
        that plugin's ``display_model``. These override the options otherwise
        passed to the plugin, including whole style dictionaries such as
        ``model_kwargs``. Pass shared axes, residual, and legend options to
        this function directly. Entries for known datasets outside ``data``
        are unused.
    :param min_rate: (optional) rebin to keep this minimum rate in each channel
    (if possible). If one number is provided, the same minimum rate is used for each
    dataset, otherwise a list can be provided with the minimum rate for each dataset
    :param data_cmap: (str) (optional) the color map used to extract automatically the
    colors for the data
    :param model_cmap: (str) (optional) the color map used to extract automatically the
    colors for the models
    :param data_colors: (optional) a tuple or list with the color for each dataset
    :param model_colors: (optional) a tuple or list with the color for each folded model
    :param data_color: (optional) color for all datasets
    :param model_color: (optional) color for all folded models
    :param show_legend: (optional) if True (default), shows a legend
    :param step: (optional) if True (default), show the folded model as steps, if False,
    the folded model is plotted
    :param model_subplot: (optional) axe(s) to plot to for overplotting with linear
    interpolation between each bin
    :param data_per_plot: (optional) Can specify how many detectors should be plotted in
    one plot. If there are more detectors than this number it will split it up in
    several plots
    :param show_background: (optional) Also show the background
    :param source_only: (optional) Plot only source (total data - background)
    :param background_cmap: (str) (optional) the color map used to extract automatically
    the colors for the background
    :param background_colors: (optional) a tuple or list with the color for each
    background
    :param background_color: (optional) color for all backgrounds
    :return: Matplotlib figure, or a list of figures when split by ``data_per_plot``.
    """

    dataset_kwargs = _validate_dataset_kwargs(dataset_kwargs, analysis.data_list)

    # If the user supplies a subset of the data, we will use that

    if not data:
        data_keys = list(analysis.data_list.keys())
    elif isinstance(data, str):
        data_keys = (data,)
    else:
        data_keys = data

    # Now we want to make sure that we only grab OGIP plugins

    new_data_keys = []
    if has_GammapyLike:
        from gammapy_plugin.gammapy_like import GammapyLike

    for key in data_keys:
        # Make sure it is a valid key
        if key in list(analysis.data_list.keys()):
            if isinstance(analysis.data_list[key], speclike.SpectrumLike):
                new_data_keys.append(key)
            elif FermiLATLike_flag and isinstance(
                analysis.data_list[key], FermiLATLike
            ):
                new_data_keys.append(key)
            elif FermipyLike_flag and isinstance(analysis.data_list[key], FermipyLike):
                new_data_keys.append(key)
            elif has_GammapyLike and isinstance(analysis.data_list[key], GammapyLike):
                new_data_keys.append(key)
            else:
                log.warning(
                    "Dataset %s is not of the SpectrumLike, FermiLATLike or "
                    "FermipyLATLike kind. Cannot be plotted by "
                    "display_spectrum_model_counts" % key
                )

    if not new_data_keys:
        raise ValueError(
            "No supported spectrum datasets selected. "
            "Use the dataset names in analysis.data_list."
        )

    data_keys = new_data_keys

    # default settings

    _sub_menu: BinnedSpectrumPlot = threeML_config.plugins.ogip.fit_plot

    # Default is to show the model with steps
    step = _sub_menu.step

    data_cmap = _sub_menu.data_cmap.value
    model_cmap = _sub_menu.model_cmap.value
    background_cmap = _sub_menu.background_cmap.value

    # Legend is on by default
    show_legend = _sub_menu.show_legend

    show_residuals = _sub_menu.show_residuals

    show_background: bool = _sub_menu.show_background

    # Default colors

    _cmap_len = max(len(data_keys), _sub_menu.n_colors)

    data_colors = cmap_intervals(_cmap_len, data_cmap)
    model_colors = cmap_intervals(_cmap_len, model_cmap)
    background_colors = cmap_intervals(_cmap_len, background_cmap)

    # Now override defaults according to the optional keywords, if present

    if "show_data" in kwargs:
        show_data = bool(kwargs.pop("show_data"))

    else:
        show_data = True

    if "show_legend" in kwargs:
        show_legend = bool(kwargs.pop("show_legend"))

    if "show_residuals" in kwargs:
        show_residuals = bool(kwargs.pop("show_residuals"))

    if "step" in kwargs:
        step = bool(kwargs.pop("step"))

    if "min_rate" in kwargs:
        min_rate = kwargs.pop("min_rate")

        # If min_rate is a floating point, use the same for all datasets, otherwise use
        # the provided ones

        try:
            min_rate = float(min_rate)

            min_rates = [min_rate] * len(data_keys)

        except TypeError:
            min_rates = list(min_rate)

            if len(min_rates) < len(data_keys):
                log.error(
                    "If you provide different minimum rates for each data set, you need"
                    "to provide an iterable of the same length of the number of "
                    "datasets"
                )
                raise ValueError()

    else:
        # This is the default (no rebinning)

        min_rates = [NO_REBIN] * len(data_keys)

    if "data_per_plot" in kwargs:
        data_per_plot = int(kwargs.pop("data_per_plot"))
        if data_per_plot < 1:
            raise ValueError("data_per_plot must be positive")
    else:
        data_per_plot = len(data_keys)

    if "data_cmap" in kwargs:
        if len(data_keys) <= data_per_plot:
            _cmap_len = max(len(data_keys), _sub_menu.n_colors)

            data_colors = cmap_intervals(_cmap_len, kwargs.pop("data_cmap"))
        else:
            _cmap_len = max(data_per_plot, _sub_menu.n_colors)

            data_colors_base = cmap_intervals(_cmap_len, kwargs.pop("data_cmap"))
            data_colors = []
            for i in range(len(data_keys)):
                data_colors.append(data_colors_base[i % data_per_plot])

    elif "data_colors" in kwargs:
        data_colors = kwargs.pop("data_colors")

        if len(data_colors) < len(data_keys):
            log.error(
                "You need to provide at least a number of data colors equal to the "
                "number of datasets"
            )
            raise ValueError()

    elif _sub_menu.data_color is not None:
        data_colors = [_sub_menu.data_color] * len(data_keys)

    # always override
    if "data_color" in kwargs:
        data_colors = [kwargs.pop("data_color")] * len(data_keys)

    if "model_cmap" in kwargs:
        if len(data_keys) <= data_per_plot:
            _cmap_len = max(len(data_keys), _sub_menu.n_colors)

            model_colors = cmap_intervals(_cmap_len, kwargs.pop("model_cmap"))
        else:
            _cmap_len = max(data_per_plot, _sub_menu.n_colors)

            model_colors_base = cmap_intervals(_cmap_len, kwargs.pop("model_cmap"))
            model_colors = []
            for i in range(len(data_keys)):
                model_colors.append(model_colors_base[i % data_per_plot])

    elif "model_colors" in kwargs:
        model_colors = kwargs.pop("model_colors")

        if len(model_colors) < len(data_keys):
            log.error(
                "You need to provide at least a number of model colors equal to the "
                "number of datasets"
            )
            raise ValueError()

    elif _sub_menu.model_color is not None:
        model_colors = [_sub_menu.model_color] * len(data_keys)

    # always overide
    if "model_color" in kwargs:
        model_colors = [kwargs.pop("model_color")] * len(data_keys)

    if "background_cmap" in kwargs:
        if len(data_keys) <= data_per_plot:
            background_colors = cmap_intervals(
                len(data_keys), kwargs.pop("background_cmap")
            )
        else:
            background_colors_base = cmap_intervals(
                data_per_plot, kwargs.pop("background_cmap")
            )
            background_colors = []
            for i in range(len(data_keys)):
                background_colors.append(background_colors_base[i % data_per_plot])

    elif "background_colors" in kwargs:
        background_colors = kwargs.pop("background_colors")

        if len(background_colors) < len(data_keys):
            log.error(
                "You need to provide at least a number of background colors equal to "
                "the number of datasets"
            )
            raise ValueError()

    elif _sub_menu.background_color is not None:
        background_colors = [_sub_menu.background_color] * len(data_keys)

    # always override
    if "background_color" in kwargs:
        background_colors = [kwargs.pop("background_color")] * len(data_keys)

    ratio_residuals = bool(kwargs.pop("ratio_residuals", False))

    if "model_labels" in kwargs:
        model_labels = kwargs.pop("model_labels")

        if len(model_labels) != len(data_keys):
            log.error("You must have the same number of model labels as data sets")
            raise ValueError()
    else:
        model_labels = ["%s Model" % analysis.data_list[key]._name for key in data_keys]

    if "background_labels" in kwargs:
        background_labels = kwargs.pop("background_labels")

        if len(background_labels) != len(data_keys):
            log.error("You must have the same number of background labels as data sets")
            raise ValueError()

    else:
        background_labels = [
            "%s Background" % analysis.data_list[key]._name for key in data_keys
        ]

    if "source_only" in kwargs:
        source_only = kwargs.pop("source_only")

        if type(source_only) is not bool:
            log.error("source_only must be a boolean")
            raise TypeError()

    else:
        source_only = True

    if "show_background" in kwargs:
        show_background = kwargs.pop("show_background")

        if type(show_background) is not bool:
            log.error("show_background must be a boolean")
            raise TypeError()

    data_kwargs = None

    if "data_kwargs" in kwargs:
        data_kwargs = kwargs.pop("data_kwargs")

    model_kwargs = None

    if "model_kwargs" in kwargs:
        model_kwargs = kwargs.pop("model_kwargs")

    n_plots = (len(data_keys) + data_per_plot - 1) // data_per_plot

    plots = [
        ResidualPlot(
            show_residuals=show_residuals, ratio_residuals=ratio_residuals, **kwargs
        )
        for _ in range(n_plots)
    ]

    datasets = zip(
        data_keys,
        data_colors,
        model_colors,
        background_colors,
        min_rates,
        model_labels,
        background_labels,
    )
    for index, (
        key,
        data_color,
        model_color,
        background_color,
        min_rate,
        model_label,
        background_label,
    ) in enumerate(datasets):
        plot = plots[index // data_per_plot]
        plugin_kwargs = dict(
            data_color=data_color,
            model_color=model_color,
            min_rate=min_rate,
            step=step,
            show_residuals=show_residuals,
            show_data=show_data,
            show_legend=show_legend,
            ratio_residuals=ratio_residuals,
            model_label=model_label,
            model_subplot=plot.axes,
            show_background=show_background,
            source_only=source_only,
            background_color=background_color,
            background_label=background_label,
            model_kwargs=model_kwargs,
            data_kwargs=data_kwargs,
        )
        plugin_kwargs.update(dataset_kwargs.get(key, {}))
        analysis.data_list[key].display_model(**plugin_kwargs)

    if n_plots == 1:
        return plots[0].figure
    return [plot.figure for plot in plots]


def display_photometry_model_magnitudes(
    analysis, data=(), *, dataset_kwargs=None, **kwargs
):
    """Display the fitted model magnitudes of one or more photometry plugins.

    :param analysis: Fitted analysis containing the datasets to plot.
    :param data: Dataset names to plot. Defaults to all photometry datasets.
    :param dataset_kwargs: Mapping from dataset names to keyword arguments for
        that plugin's ``plot`` method (for example ``model_label`` or
        ``show_data``). These override the options otherwise passed to the plugin,
        including whole style dictionaries such as ``model_kwargs``. Pass shared
        axes, residual, and legend options to this function directly. Entries for
        known datasets outside ``data`` are unused.
    :param kwargs: Shared plot options, such as ``data_cmap``, ``model_cmap``,
        ``model_kwargs``, ``data_kwargs``, ``show_residuals`` and ``show_legend``.
        Photometry supports standardized residuals, so ``ratio_residuals=True``
        is invalid. Other options, such as ``figsize``, are used to create the figure.
    :return: The shared ``ResidualPlot``.
    """

    dataset_kwargs = _validate_dataset_kwargs(dataset_kwargs, analysis.data_list)

    if kwargs.pop("ratio_residuals", False):
        raise ValueError("Photometry does not support ratio_residuals=True")

    # If the user supplies a subset of the data, we will use that

    if not data:
        data_keys = list(analysis.data_list.keys())
    elif isinstance(data, str):
        data_keys = (data,)
    else:
        data_keys = data

    # Now we want to make sure that we only grab OGIP plugins

    new_data_keys = []

    for key in data_keys:
        # Make sure it is a valid key
        if key in list(analysis.data_list.keys()):
            if isinstance(analysis.data_list[key], photolike.PhotometryLike):
                new_data_keys.append(key)

            else:
                custom_warnings.warn(
                    "Dataset %s is not a photometry dataset. Cannot be plotted by "
                    "display_photometry_model_magnitudes" % key
                )

    if not new_data_keys:
        raise ValueError(
            "No supported photometry datasets selected. "
            "Use the dataset names in analysis.data_list."
        )

    data_keys = new_data_keys

    show_residuals = True

    if "show_residuals" in kwargs:
        show_residuals = kwargs.pop("show_residuals")

    data_cmap = threeML_config.plugins.photo.fit_plot.data_cmap.value  # plt.cm.rainbow

    model_cmap = threeML_config.plugins.photo.fit_plot.model_cmap.value

    # Legend is on by default
    show_legend = True

    # Default colors

    data_colors = cmap_intervals(len(data_keys), data_cmap)
    model_colors = cmap_intervals(len(data_keys), model_cmap)

    if "data_color" in kwargs:
        data_colors = [kwargs.pop("data_color")] * len(data_keys)

    if "model_color" in kwargs:
        model_colors = [kwargs.pop("model_color")] * len(data_keys)

    # Now override defaults according to the optional keywords, if present

    if "show_legend" in kwargs:
        show_legend = bool(kwargs.pop("show_legend"))

    if "data_cmap" in kwargs:
        data_cmap = kwargs.pop("data_cmap")
        data_colors = cmap_intervals(len(data_keys), data_cmap)

    if "model_cmap" in kwargs:
        model_cmap = kwargs.pop("model_cmap")
        model_colors = cmap_intervals(len(data_keys), model_cmap)

    if "data_colors" in kwargs:
        data_colors = kwargs.pop("data_colors")

        if len(data_colors) < len(data_keys):
            log.error(
                "You need to provide at least a number of data colors equal to the "
                "number of datasets"
            )
            raise ValueError()

    if "model_colors" in kwargs:
        model_colors = kwargs.pop("model_colors")

        if len(model_colors) < len(data_keys):
            log.error(
                "You need to provide at least a number of model colors equal to the "
                "number of datasets"
            )
            raise ValueError()

    data_kwargs = None

    if "data_kwargs" in kwargs:
        data_kwargs = kwargs.pop("data_kwargs")

    model_kwargs = None

    if "model_kwargs" in kwargs:
        model_kwargs = kwargs.pop("model_kwargs")

    residual_plot = ResidualPlot(show_residuals=show_residuals, **kwargs)

    # go thru the detectors
    for key, data_color, model_color in zip(data_keys, data_colors, model_colors):
        plugin_kwargs = dict(
            model_subplot=residual_plot.axes,
            model_color=model_color,
            data_color=data_color,
            model_kwargs=model_kwargs,
            data_kwargs=data_kwargs,
            show_residuals=show_residuals,
            show_legend=show_legend,
        )
        plugin_kwargs.update(dataset_kwargs.get(key, {}))
        analysis.data_list[key].plot(**plugin_kwargs)

    return residual_plot
