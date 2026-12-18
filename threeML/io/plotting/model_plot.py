import logging

__author__ = "grburgess"

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import quantity_support

from threeML.config.config import threeML_config
from threeML.io.calculate_flux import (
    _collect_sums_into_dictionaries,
    _setup_analysis_dictionaries,
)
from threeML.io.package_data import get_path_of_data_file
from threeML.io.plotting.cmap_cycle import cmap_intervals

if threeML_config.plotting.use_threeml_style:
    plt.style.use(str(get_path_of_data_file("threeml.mplstyle")))


log = logging.getLogger(__name__)


class _ConfigDefault:
    def __repr__(self):
        return "USE_CONFIG"


_USE_CONFIG = _ConfigDefault()


def plot_point_source_spectra(*analysis_results, **kwargs):
    log.error("plot_point_source_spectra() has been replaced by plot_spectra().")
    return plot_spectra(*analysis_results, **kwargs)


def plot_spectra(
    *analysis_results,
    sources_to_use=(),
    include_extended=False,
    use_components=False,
    components_to_use=(),
    sum_sources=False,
    energy_unit=_USE_CONFIG,
    flux_unit=_USE_CONFIG,
    ene_min=_USE_CONFIG,
    ene_max=_USE_CONFIG,
    num_ene=_USE_CONFIG,
    best_fit="median",
    show_contours=True,
    confidence_level=0.68,
    equal_tailed=True,
    fit_cmap=_USE_CONFIG,
    contour_cmap=_USE_CONFIG,
    fit_colors=None,
    contour_colors=None,
    plot_style_kwargs=_USE_CONFIG,
    contour_style_kwargs=_USE_CONFIG,
    show_legend=_USE_CONFIG,
    legend_kwargs=_USE_CONFIG,
    subplot=None,
    xscale="log",
    yscale="log",
) -> plt.Figure:
    """Plot fitted source spectra.

    Options marked ``USE_CONFIG`` default to the current settings in
    ``threeML_config.model_plot.point_source_plot``.

    :param analysis_results: One or more results objects from fitted analyses,
        such as ``jl.results`` or ``bayes.results``.
    :param sources_to_use: Source names to plot. An empty selection uses all
        eligible sources.
    :param include_extended: Also plot extended source spectra.
    :param use_components: Plot individual spectral components.
    :param components_to_use: Component names to plot when ``use_components``
        is true. An empty selection uses all components; include ``"total"``
        to also plot the total spectrum.
    :param sum_sources: Sum spectra separately for MLE and Bayesian results.
    :param energy_unit: Astropy spectral unit for the x-axis (e.g. ``"keV"``
        or ``"Hz"``).
    :param flux_unit: Astropy flux unit for the y-axis.
    :param ene_min: Lower spectral bound, as a number in ``energy_unit`` or
        an Astropy Quantity. Both bounds must be numbers or both Quantities.
    :param ene_max: Upper spectral bound, in the same form as ``ene_min``.
    :param num_ene: Number of points at which to evaluate the spectra.
    :param best_fit: Statistic for the central curve: ``"median"`` or
        ``"average"``.
    :param show_contours: Show uncertainty bands.
    :param confidence_level: Fraction to use for the uncertainty intervals.
    :param equal_tailed: Use equal-tailed Bayesian intervals. If false, use
        highest posterior density intervals.
    :param fit_cmap: Matplotlib colormap name for the central curves.
    :param contour_cmap: Matplotlib colormap name for the uncertainty bands.
    :param fit_colors: Override ``fit_cmap`` with one color string or a list
        of colors for individual curves. Applies when ``sum_sources`` is false.
    :param contour_colors: Override ``contour_cmap`` with one color string or
        a list of colors for individual bands. Applies when ``sum_sources``
        is false.
    :param plot_style_kwargs: Styling options passed to Matplotlib's ``plot``.
    :param contour_style_kwargs: Styling options passed to ``fill_between``.
    :param show_legend: Show the legend.
    :param legend_kwargs: Options passed to Matplotlib's ``legend``.
    :param subplot: Existing Matplotlib Axes to plot on, if supplied.
    :param xscale: X-axis scale, typically ``"log"`` or ``"linear"``.
    :param yscale: Y-axis scale, typically ``"log"`` or ``"linear"``.
    :return: Matplotlib figure containing the spectra.
    """

    # allow matplotlib to plot quantities to the access

    quantity_support()

    config = threeML_config.model_plot.point_source_plot
    if energy_unit is _USE_CONFIG:
        energy_unit = config.ene_unit
    if flux_unit is _USE_CONFIG:
        flux_unit = config.flux_unit
    if ene_min is _USE_CONFIG:
        ene_min = config.emin
    if ene_max is _USE_CONFIG:
        ene_max = config.emax
    if num_ene is _USE_CONFIG:
        num_ene = config.num_ene
    if fit_cmap is _USE_CONFIG:
        fit_cmap = config.fit_cmap.value
    if contour_cmap is _USE_CONFIG:
        contour_cmap = config.contour_cmap.value
    if plot_style_kwargs is _USE_CONFIG:
        plot_style_kwargs = config.plot_style
    if contour_style_kwargs is _USE_CONFIG:
        contour_style_kwargs = config.contour_style
    if show_legend is _USE_CONFIG:
        show_legend = config.show_legend
    if legend_kwargs is _USE_CONFIG:
        legend_kwargs = config.legend_style

    if isinstance(ene_min, u.Quantity) != isinstance(ene_max, u.Quantity):
        raise TypeError(
            "ene_min and ene_max must both be Quantities or both be numbers"
        )

    if isinstance(ene_max, u.Quantity):
        energy_range = np.linspace(ene_min, ene_max, num_ene)

        if xscale == "log":
            energy_range = (
                np.logspace(
                    np.log10(energy_range.min().value),
                    np.log10(energy_range.max().value),
                    num_ene,
                )
                * energy_range.unit
            )

            energy_range = energy_range.to(energy_unit, equivalencies=u.spectral())

    else:
        energy_range = np.logspace(
            np.log10(ene_min),
            np.log10(ene_max),
            num_ene,
        ) * u.Unit(energy_unit)

        # scale the units to the defaults

        ene_min = ene_min * u.Unit(energy_unit)
        ene_max = ene_max * u.Unit(energy_unit)

    (
        mle_analyses,
        bayesian_analyses,
        num_sources_to_plot,
        duplicate_keys,
    ) = _setup_analysis_dictionaries(
        analysis_results,
        energy_range,
        energy_unit,
        flux_unit,
        use_components,
        components_to_use,
        confidence_level,
        equal_tailed,
        differential=True,
        sources_to_use=sources_to_use,
        include_extended=include_extended,
    )

    # we are now ready to plot.
    # all calculations have been made.

    use_average = best_fit == "average"

    # if we are not going to sum sources

    if not sum_sources:
        if fit_colors is None:
            color_fit = cmap_intervals(num_sources_to_plot + 1, fit_cmap)

        else:
            # duck typing
            if isinstance(fit_colors, str):
                color_fit = [fit_colors] * num_sources_to_plot

            elif isinstance(fit_colors, list):
                assert len(fit_colors) == num_sources_to_plot, (
                    "list of colors (%d) must be the same length as sources to plot "
                    "(%s)" % (len(fit_colors), num_sources_to_plot)
                )

                color_fit = fit_colors

            else:
                raise ValueError(
                    "Can not setup color, wrong type:",
                    type(fit_colors),
                )

        if contour_colors is None:
            color_contour = cmap_intervals(num_sources_to_plot + 1, contour_cmap)

        else:
            # duck typing
            if isinstance(contour_colors, str):
                color_contour = [contour_colors] * num_sources_to_plot

            elif isinstance(contour_colors, list):
                assert len(contour_colors) == num_sources_to_plot, (
                    "list of colors (%d) must be the same length as sources to plot "
                    "(%s)" % (len(contour_colors), num_sources_to_plot)
                )

                color_contour = contour_colors

            else:
                raise ValueError(
                    "Can not setup contour color, wrong type:",
                    type(contour_colors),
                )

        color_itr = 0

        # go thru the mle analysis and plot spectra

        plotter = SpectralContourPlot(
            num_sources_to_plot,
            xscale=xscale,
            yscale=yscale,
            show_legend=show_legend,
            plot_kwargs=plot_style_kwargs,
            contour_kwargs=contour_style_kwargs,
            legend_kwargs=legend_kwargs,
            emin=ene_min,
            emax=ene_max,
            subplot=subplot,
        )

        for key in list(mle_analyses.keys()):
            # we won't assume to plot the total until the end

            plot_total = False

            if use_components:
                # if this source has no components or none that we wish to plot
                # then we will plot the total spectrum after this

                if (not list(mle_analyses[key]["components"].keys())) or (
                    "total" in components_to_use
                ):
                    plot_total = True

                for component in list(mle_analyses[key]["components"].keys()):
                    positive_error = None
                    negative_error = None

                    # extract the information and plot it

                    if use_average:
                        best_fit = mle_analyses[key]["components"][component].average

                    else:
                        best_fit = mle_analyses[key]["components"][component].median

                    if show_contours:
                        positive_error = mle_analyses[key]["components"][
                            component
                        ].upper_error
                        negative_error = mle_analyses[key]["components"][
                            component
                        ].lower_error

                        neg_mask = negative_error <= 0

                        # replace with small number

                        negative_error[neg_mask] = min(best_fit) * 0.9

                    label = f"{key}: {component}"

                    # this is where we keep track of duplicates

                    if key in duplicate_keys:
                        label = f"{label}: MLE"

                    if mle_analyses[key]["components"][component].is_dimensionless:
                        plotter.add_dimensionless_model(
                            energy_range=energy_range,
                            best_fit=best_fit,
                            color=color_fit[color_itr],
                            upper_error=positive_error,
                            lower_error=negative_error,
                            contour_color=color_contour[color_itr],
                            label=label,
                        )

                    else:
                        plotter.add_model(
                            energy_range=energy_range,
                            best_fit=best_fit,
                            color=color_fit[color_itr],
                            upper_error=positive_error,
                            lower_error=negative_error,
                            contour_color=color_contour[color_itr],
                            label=label,
                        )

                    color_itr += 1

            else:
                plot_total = True

            if plot_total:
                # it ends up that we need to plot the total spectrum
                # which is just a repeat of the process

                if use_average:
                    best_fit = mle_analyses[key]["fitted point source"].average

                else:
                    best_fit = mle_analyses[key]["fitted point source"].median

                if show_contours:
                    positive_error = mle_analyses[key][
                        "fitted point source"
                    ].upper_error
                    negative_error = mle_analyses[key][
                        "fitted point source"
                    ].lower_error

                    neg_mask = negative_error <= 0

                    # replace with small number

                    negative_error[neg_mask] = min(best_fit) * 0.9

                else:
                    positive_error = None
                    negative_error = None

                label = f"{key}"

                if key in duplicate_keys:
                    label = f"{label}: MLE"

                plotter.add_model(
                    energy_range=energy_range,
                    best_fit=best_fit,
                    color=color_fit[color_itr],
                    upper_error=positive_error,
                    lower_error=negative_error,
                    contour_color=color_contour[color_itr],
                    label=label,
                )

                color_itr += 1

        # we will do the exact same thing for the bayesian analyses

        for key in list(bayesian_analyses.keys()):
            plot_total = False

            if use_components:
                if (not list(bayesian_analyses[key]["components"].keys())) or (
                    "total" in components_to_use
                ):
                    plot_total = True

                for component in list(bayesian_analyses[key]["components"].keys()):
                    positive_error = None
                    negative_error = None

                    if use_average:
                        best_fit = bayesian_analyses[key]["components"][
                            component
                        ].average

                    else:
                        best_fit = bayesian_analyses[key]["components"][
                            component
                        ].median

                    if show_contours:
                        positive_error = bayesian_analyses[key]["components"][
                            component
                        ].upper_error
                        negative_error = bayesian_analyses[key]["components"][
                            component
                        ].lower_error

                    label = f"{key}: {component}"

                    if key in duplicate_keys:
                        label = f"{label}: Bayesian"

                    if bayesian_analyses[key]["components"][component].is_dimensionless:
                        plotter.add_dimensionless_model(
                            energy_range=energy_range,
                            best_fit=best_fit,
                            color=color_fit[color_itr],
                            upper_error=positive_error,
                            lower_error=negative_error,
                            contour_color=color_contour[color_itr],
                            label=label,
                        )

                    else:
                        plotter.add_model(
                            energy_range=energy_range,
                            best_fit=best_fit,
                            color=color_fit[color_itr],
                            upper_error=positive_error,
                            lower_error=negative_error,
                            contour_color=color_contour[color_itr],
                            label=label,
                        )

                    color_itr += 1

            else:
                plot_total = True

            if plot_total:
                if use_average:
                    best_fit = bayesian_analyses[key]["fitted point source"].average

                else:
                    best_fit = bayesian_analyses[key]["fitted point source"].median

                positive_error = None
                negative_error = None

                if show_contours:
                    positive_error = bayesian_analyses[key][
                        "fitted point source"
                    ].upper_error
                    negative_error = bayesian_analyses[key][
                        "fitted point source"
                    ].lower_error

                label = f"{key}"

                if key in duplicate_keys:
                    label = f"{label}: Bayesian"

                plotter.add_model(
                    energy_range=energy_range,
                    best_fit=best_fit,
                    color=color_fit[color_itr],
                    upper_error=positive_error,
                    lower_error=negative_error,
                    contour_color=color_contour[color_itr],
                    label=label,
                )

                color_itr += 1

    else:
        # now we sum sources instead

        # we keep MLE and Bayes apart because it makes no
        # sense to sum them together

        (
            total_analysis_mle,
            component_sum_dict_mle,
            num_sources_to_plot,
        ) = _collect_sums_into_dictionaries(
            mle_analyses,
            use_components,
            components_to_use,
        )

        (
            total_analysis_bayes,
            component_sum_dict_bayes,
            num_sources_to_plot_bayes,
        ) = _collect_sums_into_dictionaries(
            bayesian_analyses,
            use_components,
            components_to_use,
        )

        num_sources_to_plot += num_sources_to_plot_bayes

        plotter = SpectralContourPlot(
            num_sources_to_plot,
            xscale=xscale,
            yscale=yscale,
            show_legend=show_legend,
            plot_kwargs=plot_style_kwargs,
            contour_kwargs=contour_style_kwargs,
            legend_kwargs=legend_kwargs,
            emin=ene_min,
            emax=ene_max,
            subplot=subplot,
        )

        color_fit = cmap_intervals(num_sources_to_plot, fit_cmap)
        color_contour = cmap_intervals(num_sources_to_plot, contour_cmap)
        color_itr = 0

        if use_components and list(component_sum_dict_mle.keys()):
            # we have components to plot

            for component, values in component_sum_dict_mle.items():
                summed_analysis = sum(values)

                if use_average:
                    best_fit = summed_analysis.average

                else:
                    best_fit = summed_analysis.median

                positive_error = None
                negative_error = None

                if show_contours:
                    positive_error = summed_analysis.upper_error

                    negative_error = summed_analysis.lower_error

                    neg_mask = negative_error <= 0

                    # replace with small number

                    negative_error[neg_mask] = min(best_fit) * 0.9

                if np.any([c.is_dimensionless for c in values]):
                    plotter.add_dimensionless_model(
                        energy_range=energy_range,
                        best_fit=best_fit,
                        color=color_fit[color_itr],
                        upper_error=positive_error,
                        lower_error=negative_error,
                        contour_color=color_contour[color_itr],
                        label=f"{component}: MLE",
                    )

                else:
                    plotter.add_model(
                        energy_range=energy_range,
                        best_fit=best_fit,
                        color=color_fit[color_itr],
                        upper_error=positive_error,
                        lower_error=negative_error,
                        contour_color=color_contour[color_itr],
                        label=f"{component}: MLE",
                    )

                color_itr += 1

        if total_analysis_mle:
            # we will sum and plot the total
            # analysis

            summed_analysis = sum(total_analysis_mle)

            if use_average:
                best_fit = summed_analysis.average

            else:
                best_fit = summed_analysis.median

            positive_error = None
            negative_error = None

            if show_contours:
                positive_error = best_fit + summed_analysis.upper_error

                negative_error = best_fit - summed_analysis.lower_error

                neg_mask = negative_error <= 0

                # replace with small number

                negative_error[neg_mask] = min(best_fit) * 0.9

            plotter.add_model(
                energy_range=energy_range,
                best_fit=best_fit,
                color=color_fit[color_itr],
                upper_error=positive_error,
                lower_error=negative_error,
                contour_color=color_contour[color_itr],
                label="total: MLE",
            )

            color_itr += 1

        if use_components and list(component_sum_dict_bayes.keys()):
            # we have components to plot

            for component, values in component_sum_dict_bayes.items():
                summed_analysis = sum(values)

                if use_average:
                    best_fit = summed_analysis.average

                else:
                    best_fit = summed_analysis.median

                positive_error = None
                negative_error = None

                if show_contours:
                    positive_error = summed_analysis.upper_error

                    negative_error = summed_analysis.lower_error

                if np.any([c.is_dimensionless for c in values]):
                    plotter.add_dimensionless_model(
                        energy_range=energy_range,
                        best_fit=best_fit,
                        color=color_fit[color_itr],
                        upper_error=positive_error,
                        lower_error=negative_error,
                        contour_color=color_contour[color_itr],
                        label=f"{component}: Bayesian",
                    )

                else:
                    plotter.add_model(
                        energy_range=energy_range,
                        best_fit=best_fit,
                        color=color_fit[color_itr],
                        upper_error=positive_error,
                        lower_error=negative_error,
                        contour_color=color_contour[color_itr],
                        label=f"{component}: Bayesian",
                    )

                color_itr += 1

        if total_analysis_bayes:
            # we will sum and plot the total
            # analysis

            summed_analysis = sum(total_analysis_bayes)

            if use_average:
                best_fit = summed_analysis.average

            else:
                best_fit = summed_analysis.median

            positive_error = None
            negative_error = None

            if show_contours:
                positive_error = summed_analysis.upper_error

                negative_error = summed_analysis.lower_error

            plotter.add_model(
                energy_range=energy_range,
                best_fit=best_fit,
                color=color_fit[color_itr],
                upper_error=positive_error,
                lower_error=negative_error,
                contour_color=color_contour[color_itr],
                label="total: Bayesian",
            )

        color_itr += 1

    return plotter.finalize(energy_unit)


class SpectralContourPlot:
    def __init__(
        self,
        n_total,
        xscale="log",
        yscale="log",
        show_legend=True,
        plot_kwargs=None,
        contour_kwargs=None,
        legend_kwargs=None,
        emin=None,
        emax=None,
        subplot=None,
    ):
        """
        Class to handle plotting of multiple spectral models with contours.

        :param n_total: total number of models to plot
        :param xscale: 'log' or 'linear'
        :param yscale: 'log' or 'linear'
        :param show_legend: True or False to show legend
        :param plot_kwargs: dictionary of MPL plot styling for the best fit curve
        :param contour_kwargs: dictionary of MPL plot styling for the contour regions
        :param legend_kwargs: dictionary of MPL plot styling for the legend
        :param emin: minimum energy to plot
        :param emax: maximum energy to plot
        :param subplot: subplot to use
        """
        self._n_total = n_total

        self._show_legend = show_legend
        self._legend_kwargs = legend_kwargs
        self._emin = emin
        self._emax = emax
        self._plot_kwargs = plot_kwargs
        self._contour_kwargs = contour_kwargs

        if subplot is None:
            self._fig, self._ax = plt.subplots()

        else:
            self._ax = subplot

            self._fig = self._ax.get_figure()

        self._ax_right = None
        self._n_plotted = 0

        self._xscale = xscale
        self._yscale = yscale

    def add_model(
        self,
        energy_range,
        best_fit,
        color,
        upper_error=None,
        lower_error=None,
        contour_color=None,
        label="model",
    ):
        """
        Add a model to the plot.

        :param energy_range: array of energies to plot
        :param best_fit: array of best fit values to plot
        :param color: color of the best fit line
        :param upper_error: array of upper error values to plot
        :param lower_error: array of lower error values to plot
        :param contour_color: color of the contour region
        :param label: label for the model
        """

        self._ax.plot(
            energy_range,
            best_fit,
            color=color,
            label=label,
            **self._plot_kwargs,
        )

        if (upper_error is not None) and (lower_error is not None):
            self._ax.fill_between(
                energy_range,
                lower_error,
                upper_error,
                facecolor=contour_color,
                **self._contour_kwargs,
            )

    def add_dimensionless_model(
        self,
        energy_range,
        best_fit,
        color,
        upper_error=None,
        lower_error=None,
        contour_color=None,
        label="model",
    ):
        """
        Add a dimensionless model to the plot.

        :param energy_range: array of energies to plot
        :param best_fit: array of best fit values to plot
        :param color: color of the best fit line
        :param upper_error: array of upper error values to plot
        :param lower_error: array of lower error values to plot
        :param contour_color: color of the contour region
        :param label: label for the model
        """
        if self._n_total > 1:
            if self._ax_right is None:
                self._ax_right = self._ax.twinx()

            self._ax_right.plot(
                energy_range,
                best_fit,
                color=color,
                label=label,
                **self._plot_kwargs,
            )

            if (upper_error is not None) and (lower_error is not None):
                self._ax_right.fill_between(
                    energy_range,
                    lower_error,
                    upper_error,
                    facecolor=contour_color,
                    **self._contour_kwargs,
                )

        else:
            self.add_model(
                energy_range,
                best_fit,
                color,
                upper_error,
                lower_error,
                contour_color,
                label,
            )

    def finalize(self, energy_unit):
        """
        Finalize the plot by setting scales, legends, and limits.
        :param energy_unit: spectral unit for the x-axis
        :return: matplotlib figure
        """
        self._ax.set_xscale(self._xscale)
        self._ax.set_yscale(self._yscale)

        if self._show_legend:
            self._ax.legend(**self._legend_kwargs)

        if self._ax_right is not None:
            self._ax_right.set_yscale(self._yscale)

            self._ax_right.set_ylabel("Arbitrary units")

            if self._show_legend:
                self._ax_right.legend(**self._legend_kwargs)

        log.debug("converting %s to %s", self._emin.unit, energy_unit)

        try:
            self._ax.set_xlim(
                [
                    self._emin.to(energy_unit, equivalencies=u.spectral()),
                    self._emax.to(energy_unit, equivalencies=u.spectral()),
                ]
            )

        except Exception:
            pass

        if isinstance(self._emin, u.Quantity) and self._show_legend:
            # This workaround is needed because of a bug in astropy that would break the
            # plotting of the legend
            # (see issue #7504 in the Astropy github repo)

            eemin = self._emin.to(
                self._ax.xaxis.get_units(), equivalencies=u.spectral()
            ).value
            eemax = self._emax.to(
                self._ax.xaxis.get_units(), equivalencies=u.spectral()
            ).value

            self._ax.set_xlim([eemin, eemax])

            # self._ax.xaxis.set_converter(None)

        return self._fig
