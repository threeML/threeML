import os
import shutil

import pytest
import requests
from threeML.config import threeML_config
from threeML import download_LLE_trigger_data
from threeML.exceptions.custom_exceptions import TriggerDoesNotExist
from threeML.io.network import internet_connection_is_active
from threeML.utils.data_download.Fermi_LAT.download_LAT_data import download_LAT_data

skip_if_internet_is_not_available = pytest.mark.skipif(
    not internet_connection_is_active(), reason="No active internet connection"
)

try:
    import GtApp

    # dummy call
    GtApp.GtApp("gtltcubesun", "Likelihood")

except ImportError:
    has_Fermi = False

else:
    has_Fermi = True

# This defines a decorator which can be applied to single tests to
# skip them if the condition is not met
skip_if_LAT_is_not_available = pytest.mark.skipif(
    not has_Fermi,
    reason="Fermi Science Tools not installed",
)


@skip_if_internet_is_not_available
@skip_if_LAT_is_not_available
def test_download_LAT_data(fermi_workdir):
    # Crab
    ra = 83.6331
    dec = 22.0199
    tstart = "2010-01-01 00:00:00"
    tstop = "2010-01-02 00:00:00"

    temp_dir = fermi_workdir / "_download_temp"
    resp = requests.get(threeML_config.LAT.query_form)
    if "<title>FSSC LAT Data Server Maintenance page</title>" in resp.text:
        pytest.xfail()

    ft1, ft2 = download_LAT_data(
        ra,
        dec,
        20.0,
        tstart,
        tstop,
        time_type="Gregorian",
        destination_directory=temp_dir,
    )

    assert os.path.exists(ft1)
    assert os.path.exists(ft2)

    shutil.rmtree(temp_dir)


@skip_if_internet_is_not_available
def test_download_LLE_data(tmp_path):
    # test good trigger names
    good_triggers = ["080916009", "bn080916009", "GRB080916009"]

    temp_dir = tmp_path / "_download_temp"

    for i, trigger in enumerate(good_triggers):
        dl_info = download_LLE_trigger_data(
            trigger_name=trigger, destination_directory=temp_dir
        )

        assert os.path.exists(dl_info["rsp"])
        assert os.path.exists(dl_info["lle"])

        # we can rely on the non-repeat download to go fast

        if i == len(good_triggers) - 1:
            shutil.rmtree(temp_dir)

    # Now test that bad names block us

    with pytest.raises(NameError):
        download_LLE_trigger_data(
            trigger_name="blah080916009", destination_directory=temp_dir
        )

    with pytest.raises(TypeError):
        download_LLE_trigger_data(trigger_name=80916009, destination_directory=temp_dir)

    with pytest.raises(NameError):
        download_LLE_trigger_data(
            trigger_name="bn08a916009", destination_directory=temp_dir
        )

    with pytest.raises(TriggerDoesNotExist):
        download_LLE_trigger_data(
            trigger_name="080916008", destination_directory=temp_dir
        )
