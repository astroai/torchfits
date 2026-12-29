"""Files in object stores: on which server they are, workers that are forked, and errors.
A small web server is the store, which obstore asks without a key."""

from __future__ import annotations

import pytest

import torchfits
from _web import image, serve
from torchfits._cache_store import entry_name
from torchfits._sources import open_source, redact_uri
from torchfits._sources.base import SourceAuthError, TransientFetchError
from torchfits._sources.objstore import _SERVER_ENV, _map_error
from torchfits.data import FitsImageDataset, remote


@pytest.fixture(autouse=True)
def usual_servers(monkeypatch, tmp_path):
    for name in _SERVER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("TORCHFITS_OFFLINE", raising=False)


@pytest.fixture
def sky(monkeypatch):
    """A server with one bucket, ``sky``, and what puts an object there."""
    pytest.importorskip("obstore")
    with serve() as web:
        use(monkeypatch, web)
        yield web


def use(monkeypatch, web):
    monkeypatch.setenv("AWS_ENDPOINT_URL", web.base)
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    monkeypatch.setenv("AWS_REGION", "here")


def value_of(url):
    return torchfits.read(url).unique().tolist()


def opened(url):
    with torchfits.open(url) as file:
        return file[0].to_tensor().unique().tolist()


@pytest.mark.parametrize(
    "scheme, variables",
    [
        ("s3", {"AWS_ENDPOINT_URL": "http://user:SECRET@here:9000/"}),
        ("s3", {"AWS_ENDPOINT_URL_S3": "https://there"}),
        ("s3", {"AWS_ENDPOINT": "there"}),
        ("gs", {"GOOGLE_BASE_URL": "http://here"}),
        ("az", {"AZURE_STORAGE_ACCOUNT_NAME": "survey"}),
        ("az", {"AZURE_STORAGE_ACCOUNT_NAME": "s", "AZURE_ENDPOINT": "http://here"}),
        ("az", {"AZURE_STORAGE_USE_EMULATOR": "true"}),
    ],
)
def test_the_same_name_on_another_server_is_another_object(
    scheme, variables, monkeypatch, tmp_path
):
    url = f"{scheme}://sky/a.fits"
    usual, usual_path = open_source(url).cache_key, remote.cache_path_for_url(url)
    usual_given = remote.cache_path_for_url(url, cache_dir=tmp_path)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    source = open_source(url)
    assert source.cache_key != usual and source.display == url
    assert "SECRET" not in source.cache_key
    assert redact_uri(source.cache_key) == source.cache_key
    assert remote.cache_path_for_url(url) != usual_path
    assert remote.cache_path_for_url(url, cache_dir=tmp_path) != usual_given
    assert usual_path.name == entry_name(url)


def staged(url):
    [name] = torchfits.stage(url)
    return value_of(name)


def in_blocks(url):
    data = FitsImageDataset(url, return_label=False, cache_layout="blocks")
    return data[0].unique().tolist()


@pytest.mark.parametrize("read", [value_of, opened, staged, in_blocks])
def test_two_servers_with_the_same_names(sky, monkeypatch, read):
    sky.files["sky/a.fits"] = image(1)
    with serve() as other:
        other.files["sky/a.fits"] = image(2)
        for _ in range(2):
            use(monkeypatch, sky)
            assert read("s3://sky/a.fits") == [1]
            use(monkeypatch, other)
            assert read("s3://sky/a.fits") == [2]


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
