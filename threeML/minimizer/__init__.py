from .._lazy_exports import setup_lazy_exports

_EXPORTS = {
    "GridMinimizer": (".grid_minimizer", []),
    "LocalMinimization": (".minimization", []),
    "GlobalMinimization": (".minimization", []),
    "MinuitMinimizer": (".minuit_minimizer", []),
    "PAGMOMinimizer": (".pagmo_minimizer", ["pygmo"]),
    "ROOTMinimizer": (".ROOT_minimizer", ["ROOT"]),
    "ScipyMinimizer": (".scipy_minimizer", []),
}

setup_lazy_exports(globals(), _EXPORTS)
