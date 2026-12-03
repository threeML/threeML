import logging
import time
import warnings

import astropy
import astropy.table as astro_table
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import get_icrs_coordinates
from astroquery.vo_conesearch import conesearch
from astroquery.vo_conesearch.exceptions import VOSError
from astropy.io.votable.exceptions import W25

# from astropy.vo.client.vos_catalog import VOSCatalog
from astroquery.vo_conesearch.vos_catalog import VOSCatalog


from threeML.io.network import internet_connection_is_active

log = logging.getLogger(__name__)


class ConeSearchFailed(RuntimeError):
    pass


# Message used by astroquery when the service answered with an empty table
_EMPTY_RESULT_MESSAGE = "returned 0 result"


class VirtualObservatoryCatalog(object):
    # Number of attempts and base wait (seconds) for cone searches failing
    # because the VO service could not be reached
    _n_attempts = 3
    _retry_wait = 5.0

    def __init__(self, name, url, description):
        self.catalog = VOSCatalog.create(name, url, description=description)

        self._get_vo_table_from_source()

        self._last_query_results = None

        # Center of the last cone search
        self._ra = None
        self._dec = None

    def search_around_source(self, source=None, radius=None, **kwargs):
        """Search for sources around the named source. The coordinates of the
        provided source are resolved using the astropy.coordinates.name_resolve
        facility.

        :param source: name of the source, like "Crab" or an astropy SkyCoord
        :param radius: radius of the search, in degrees
        :return: (ra, dec, table), where ra,dec are the coordinates of
            the source as resolved by astropy, and table is a table with
            the list of sources
        """

        # support renamed keyword
        if kwargs.get("source_name", None) is not None:
            source = get_icrs_coordinates(kwargs.get("source_name"))
            warnings.warn(
                "The 'source_name' keyword in search_around_source is deprecated, use"
                " 'source' instead",
                DeprecationWarning,
            )

        if not isinstance(source, astropy.coordinates.SkyCoord):
            sky_coord = get_icrs_coordinates(source)
        else:
            sky_coord = source

        if radius is None:
            raise ValueError("You need to provide a radius")

        ra, dec = (sky_coord.fk5.ra.value, sky_coord.fk5.dec.value)

        return ra, dec, self.cone_search(ra, dec, radius)

    def cone_search(self, ra, dec, radius):
        """Searches for sources in a cone of given radius and center.

        :param ra: decimal degrees, R.A. of the center of the cone
        :param dec: decimal degrees, Dec. of the center of the cone
        :param radius: radius in degrees
        :return: a table with the list of sources
        """

        skycoord = SkyCoord(ra=ra * u.degree, dec=dec * u.degree, frame="icrs")

        # First check that we have an active internet connection
        if not internet_connection_is_active():  # pragma: no cover
            raise ConeSearchFailed(
                "It looks like you don't have an active internet connection. Cannot "
                "continue."
            )

        votable = self._run_conesearch(skycoord, radius)

        # Save coordinates of center of cone search
        self._ra = ra
        self._dec = dec

        table = votable
        # Workaround to comply with newer versions of astroquery
        if isinstance(votable, astropy.io.votable.tree.Table):
            table = votable.to_table()

        if table is None:
            log.error("Your search returned nothing")

            return None

        table.convert_bytestring_to_unicode()

        pandas_df = table.to_pandas().set_index("name").sort_values("Search_Offset")

        str_df = pandas_df.select_dtypes([object])

        for col in str_df:
            pandas_df[col] = str_df[col]

        self._last_query_results = pandas_df

        out = self.apply_format(table)

        # This is needed to avoid strange errors
        del votable
        del table

        return out

    def _run_conesearch(self, skycoord, radius):
        """Run the astroquery cone search, retrying on transient failures.

        astroquery catches any exception raised while contacting the service,
        turns it into a W25 warning and returns None, which makes a network
        failure indistinguishable from an empty search. Here the warnings are
        recorded instead of discarded, so that an empty region (the service
        answered with 0 results) returns None, while a failure to contact the
        service is retried and finally raised as ConeSearchFailed with the
        real reason.

        :param skycoord: center of the cone
        :param radius: radius in degrees
        :return: the astroquery result, or None if the region is empty
        """

        reasons = []

        for attempt in range(1, self._n_attempts + 1):
            with warnings.catch_warnings(record=True) as caught:
                # Record all warnings, which are many from the conesearch module
                warnings.simplefilter("always")

                try:
                    votable = conesearch.conesearch(
                        skycoord,
                        radius,
                        catalog_db=self.catalog,
                        verb=3,
                        verbose=True,
                        cache=False,
                    )

                except VOSError as exc:  # pragma: no cover
                    votable = None
                    reasons = [str(exc)]

                else:
                    reasons = [
                        str(w.message)
                        for w in caught
                        if isinstance(w.message, W25)
                    ]

            if votable is not None:
                return votable

            if not reasons or all(
                _EMPTY_RESULT_MESSAGE in reason for reason in reasons
            ):
                # The service answered, the region is just empty
                return None

            if attempt < self._n_attempts:
                log.warning(
                    f"Cone search failed (attempt {attempt}/{self._n_attempts}),"
                    f" retrying in {self._retry_wait:.0f} s. Reason: {reasons[-1]}"
                )
                time.sleep(self._retry_wait * attempt)

        raise ConeSearchFailed(
            f"Cone search failed after {self._n_attempts} attempts. "
            f"Reason: {reasons[-1]}"
        )

    @property
    def ra_center(self):
        return self._ra

    @property
    def dec_center(self):
        return self._dec

    def apply_format(self, table):
        raise NotImplementedError("You have to override this!")

    def get_model(self):
        raise NotImplementedError("You have to override this!")

    def _get_vo_table_from_source(self):
        raise NotImplementedError("You have to override this!")

    def query(self, query):
        """
        query the entire VO table for the given logical argument. Queries are in the
        form of pandas queries:
        https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.quer
        y.html

        To obtain a preview of the availble columns, try catalog.variables


        :param query: pandas style query string
        :return:
        """

        assert type(query) is str, "query must be a string"

        query_results = self._vo_dataframe.query(query)

        table = astro_table.Table.from_pandas(query_results)
        name_column = astro_table.Column(name="name", data=query_results.index)
        table.add_column(name_column, index=0)

        out = self.apply_format(table)

        self._last_query_results = query_results

        return out

    def query_sources(self, *sources):
        """Query for the specific source names.

        :param sources: source(s) to search for
        :return:
        """

        valid_sources = []

        for source in sources:
            if self._source_is_valid(source):
                valid_sources.append(source)

        if valid_sources:
            query_string = " | ".join(['(index == "%s")' % x for x in valid_sources])

            query_results = self._vo_dataframe.query(query_string)

            table = astro_table.Table.from_pandas(query_results)

            name_column = astro_table.Column(name="name", data=query_results.index)
            table.add_column(name_column, index=0)

            out = self.apply_format(table)

            self._last_query_results = query_results

            return out

        else:
            RuntimeError("There were not valid sources in your search")

    def _source_is_valid(self, source):
        raise NotImplementedError("You have to override this!")

    @property
    def result(self):
        """Return a searchable pandas dataframe of results from the last query.

        :return:
        """

        return self._last_query_results.copy(deep=True)
