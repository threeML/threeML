import collections
import logging
import re
import time

import requests

from threeML.io.network import internet_connection_is_active

log = logging.getLogger(__name__)

# Timeout (seconds) for each request to xTime, number of attempts and base
# wait (seconds) between attempts
_TIMEOUT = 30
_N_ATTEMPTS = 3
_RETRY_WAIT = 5.0


class XTimeQueryFailed(RuntimeError):
    pass


def _query_xtime(xtime_url, args, pattern):
    """Query the HEASARC xTime page and parse the table of mission times,
    retrying on network errors or on a page that cannot be parsed (e.g. an
    error page returned while the service is overloaded).

    :return: list of regex matches, one per row of the xTime table
    """

    reason = None

    for attempt in range(1, _N_ATTEMPTS + 1):
        try:
            response = requests.get(xtime_url, params=args, timeout=_TIMEOUT)
            response.raise_for_status()

        except requests.RequestException as exc:
            reason = f"{type(exc).__name__}: {exc}"

        else:
            mission_info = re.findall(pattern, response.content.decode("utf8"))

            if len(mission_info) > 0:
                return mission_info

            reason = "the xTime page could not be parsed (no mission times found)"

        if attempt < _N_ATTEMPTS:
            log.warning(
                f"xTime query failed (attempt {attempt}/{_N_ATTEMPTS}), "
                f"retrying in {_RETRY_WAIT * attempt:.0f} s. Reason: {reason}"
            )
            time.sleep(_RETRY_WAIT * attempt)

    raise XTimeQueryFailed(
        f"Could not get mission times from {xtime_url} after {_N_ATTEMPTS} "
        f"attempts. Reason: {reason}"
    )


def compute_fermi_relative_mission_times(trigger_time):
    """If the user has the requests library, this function looks online to the
    HEASARC xtime utility and computes other mission times relative to the
    input MET.

    :param trigger_time: a fermi MET
    :return: mission time in a python dictionary
    """
    if not isinstance(trigger_time, str):
        try:
            trigger_time = str(trigger_time)
        except Exception:
            raise TypeError(
                "trigger_time must be convertible to string."
                + f" You passed a {type(trigger_time)}"
            )

    mission_dict = collections.OrderedDict()

    if trigger_time == "0":
        return None

    # Complements to Volodymyr Savchenko

    xtime_url = "https://heasarc.gsfc.nasa.gov/cgi-bin/Tools/xTime/xTime.pl"

    pattern = re.compile(
        r"""
        <tr>\s*
          <th[^>]*\bscope=["']?row["']?[^>]*>\s*
            <label[^>]*\bfor=["']([^"']+)["'][^>]*>
              (.*?)                # label text
            </label>
            .*?
          </th>\s*
          <td[^>]*\balign=["']?center["']?[^>]*>.*?</td>\s*
          <td[^>]*>(.*?)</td>\s*
          (?:
              <!--.*?-->           # allow full HTML comments
            | (?!</tr>).           # or any char not starting </tr>
          )*?
        </tr>
        """,
        re.S | re.X,
    )
    args = dict(
        time_in_sf=trigger_time,
        timesys_in="u",
        timesys_out="u",
        apply_clock_offset="yes",
    )

    if internet_connection_is_active():
        mission_info = _query_xtime(xtime_url, args, pattern)

        mission_dict["UTC"] = mission_info[0][-1]
        for i in range(1, len(mission_info), 1):
            key = re.sub(r"<[^>]+>", "", mission_info[i][1])
            val = mission_info[i][2]
            mission_dict[key] = val
        return mission_dict

    else:  # pragma: no cover
        return None
