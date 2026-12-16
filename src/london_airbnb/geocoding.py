"""Turn a London postcode into coordinates and a borough, with postcodes.io (D30, D31)."""

from dataclasses import dataclass
from urllib.parse import quote

import httpx

POSTCODES_URL = "https://api.postcodes.io/postcodes/"
TIMEOUT_SECONDS = 3.0
MAX_ATTEMPTS = 2


class UnknownPostcodeError(ValueError):
    """The postcode does not exist, or has no known location."""


class OutsideLondonError(ValueError):
    """The postcode is real but not in London."""


class GeocodingUnavailableError(RuntimeError):
    """postcodes.io could not be reached or did not answer properly."""


@dataclass(frozen=True)
class Location:
    """A postcode's centre point and borough."""

    latitude: float
    longitude: float
    borough: str


def geocode_postcode(postcode: str, client: httpx.Client) -> Location:
    """Return the location of a London postcode.

    A request that fails, times out or gets a server error is tried once more.
    """
    response = _get_with_retry(POSTCODES_URL + quote(postcode.strip(), safe=""), client)
    if response.status_code == httpx.codes.NOT_FOUND:
        raise UnknownPostcodeError(f"postcode {postcode!r} was not found")
    response.raise_for_status()
    match = response.json()["result"]
    # Checked before the coordinates: Channel Islands postcodes have neither.
    if match["region"] != "London":
        raise OutsideLondonError(f"postcode {postcode!r} is not in London")
    if match["latitude"] is None or match["longitude"] is None:
        raise UnknownPostcodeError(f"postcode {postcode!r} has no known location")
    return Location(match["latitude"], match["longitude"], match["admin_district"])


def _get_with_retry(url: str, client: httpx.Client) -> httpx.Response:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.get(url, timeout=TIMEOUT_SECONDS)
        except httpx.TransportError as error:
            if attempt == MAX_ATTEMPTS:
                raise GeocodingUnavailableError(
                    "the postcode lookup is unavailable, try again shortly"
                ) from error
            continue
        is_overloaded = response.status_code == httpx.codes.TOO_MANY_REQUESTS
        if not response.is_server_error and not is_overloaded:
            return response
    raise GeocodingUnavailableError(
        "the postcode lookup is unavailable, try again shortly"
    )
