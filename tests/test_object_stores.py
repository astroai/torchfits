"""Files in object stores: on which server they are, workers that are forked, and errors.
A small web server is the store, which obstore asks without a key."""

from __future__ import annotations

from torchfits._sources.base import SourceAuthError, TransientFetchError
from torchfits._sources.objstore import _map_error


def test_a_status_in_the_name_of_an_object_is_none():
    """The text of an error has the name of the object, often three times."""

    def kind(status):
        name = "timeout-403/416-reset.fits"
        return type(
            _map_error(
                RuntimeError(
                    f"Generic S3 error: Error performing GET http://here/sky/{name} in "
                    f"1ms - Server returned non-2xx status code: {status}: <?xml "
                    f'version="1.0"?>\n<Error><Key>{name}</Key><Resource>/sky/{name}'
                    "</Resource></Error>"
                ),
                f"s3://sky/{name}",
            )
        )

    assert kind(503) is TransientFetchError
    assert kind(400) is OSError
    assert kind(401) is SourceAuthError
