import pytest
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import ReadonlyConfigError

from threeML.config import (
    get_current_configuration_copy,
    show_configuration,
    update_config_with_user_configs,
)
from threeML.config.config_structure import Config


def test_default_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("THREEML_CONFIG", str(tmp_path))
    # We just need to instance the Config class, as it contains in itself the check for
    # a valid default configuration file (it will raise an exception if the file is not
    # valid)

    _ = Config()

    show_configuration()

    show_configuration("LAT")

    with pytest.raises(AssertionError):
        show_configuration("doesnotexist")

    _file_name = "_tmp_config.yml"

    get_current_configuration_copy(_file_name, overwrite=False)

    with pytest.raises(RuntimeError):
        get_current_configuration_copy(_file_name, overwrite=False)

    get_current_configuration_copy(_file_name, overwrite=True)

    assert (tmp_path / _file_name).is_file()


def test_user_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("THREEML_CONFIG", str(tmp_path))
    configs = [
        {"logging": {"usr": False, "startup_warnings": False}},
        {"parallel": {"profile_name": "test"}},
    ]

    for i, config in enumerate(configs):
        with (tmp_path / f"conf_{i}.yml").open("w") as stream:
            yaml.safe_dump(config, stream)

    with pytest.warns(UserWarning, match="logging.startup_warnings"):
        config = update_config_with_user_configs(OmegaConf.structured(Config))
    assert config.logging.usr is False
    assert config.parallel.profile_name == "test"


def test_frozen_config():
    # make sure we cannot overwrite HARD CODED things

    dummy_config = OmegaConf.structured(Config)

    with pytest.raises(ReadonlyConfigError):
        dummy_config.LAT.public_ftp_location = 4
