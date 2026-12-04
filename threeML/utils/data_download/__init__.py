from ..._lazy_exports import setup_lazy_exports

_exports = {
    "download_GBM_daily_data": (".FermiGBM", []),
    "download_GBM_trigger_data": (".FermiGBM", []),
    "download_LAT_data": (".FermiLAT", []),
    "download_LLE_trigger_data": (".FermiLAT", []),
}

setup_lazy_exports(globals(), _exports)
