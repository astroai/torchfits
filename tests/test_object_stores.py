"""Files in object stores: on which server they are, workers that are forked, and errors.
A small web server is the store, which obstore asks without a key."""

from __future__ import annotations

import os
import sys
import threading

import pytest

import torchfits
from _web import image, serve
from torchfits._cache_store import entry_name
from torchfits._sources import ObjectStoreSource, open_source, redact_uri
from torchfits._sources.base import SourceAuthError, TransientFetchError
from torchfits._sources.objstore import _SERVER_ENV, _map_error
from torchfits.data import FitsImageDataset, make_loader, remote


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


@pytest.mark.parametrize(
    "text, expected",
    [
        ("status code: 503 Slow: <RequestId>403</RequestId>", TransientFetchError),
        ("status code: 503: HostId a/401 <Time>12:00:403</Time>", TransientFetchError),
        (
            "Error after 3 retries in 403.2ms, source: status code: 502",
            TransientFetchError,
        ),
        ("status code: 400: <RequestId>7F 503 A</RequestId>", OSError),
        ("Error in 503 ms: status code: 403", SourceAuthError),
        ("HTTP status client error (403 Forbidden)", SourceAuthError),
        ("HTTP status server error (503 Service Unavailable)", TransientFetchError),
        ("HTTP/1.1 504 Gateway", TransientFetchError),
        ("<Code>401</Code>", SourceAuthError),
        ("status=429", TransientFetchError),
        ("code 4031", OSError),
        ("offset 403 of 503", OSError),
    ],
)
def test_a_status_in_an_id_or_a_time_is_none(text, expected):
    """A busy server was a refusal, which nobody asks again."""
    assert type(_map_error(RuntimeError(text), "s3://sky/a.fits")) is expected


def test_an_object_that_changes_while_its_transfer_breaks(sky, monkeypatch):
    """The rest of the old version does not come, and the new one is fetched."""
    monkeypatch.setattr("torchfits._sources.base._BACKOFF_BASE", 0.001)
    name = "sky/a.fits"
    new = image(2, side=900)

    def cut(path):
        if sky.files[name] == new:
            return None
        sky.files[name] = new
        return 2_000_000

    sky.files[name] = image(1, side=900)
    sky.cut = cut
    assert value_of(torchfits.stage("s3://sky/a.fits").paths[0]) == [2]


needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
forks = pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")


@needs_fork
@forks
@pytest.mark.parametrize("before", ["nothing", "a file", "all files"])
def test_workers_that_are_forked(sky, tmp_path, before):
    """They have none of the threads that obstore has started in their parent, and once
    waited for them for ever."""
    for number in range(8):
        sky.files[f"sky/{number}.fits"] = image(number)
    urls = [f"s3://sky/{number}.fits" for number in range(8)]
    images = FitsImageDataset(urls, return_label=False, cache_dir=tmp_path / "c")
    if before == "a file":
        assert images[5].unique() == 5
    elif before == "all files":
        assert [int(images[number].unique()) for number in range(8)] == list(range(8))
        for number in range(8):
            sky.files[f"sky/{number}.fits"] = image(10 + number)
        images = FitsImageDataset(urls, return_label=False, cache_dir=tmp_path / "d")
    for _epoch in range(2):
        loader = make_loader(
            images,
            batch_size=2,
            num_workers=2,
            shuffle=False,
            timeout=30,
            multiprocessing_context="fork",
        )
        values = [int(one.unique()) for batch in loader for one in batch]
        assert values == [number + 10 * (before == "all files") for number in range(8)]
    sky.files["sky/new.fits"] = image(3)
    assert value_of("s3://sky/new.fits") == [3]  # and so does the parent, still


def in_a_child(work):
    """Whether *work* returns true in a child process."""
    child = os.fork()
    if child == 0:
        done = 1
        try:
            done = 0 if work() else 1
        except BaseException as error:  # noqa: BLE001 - the parent shows it
            print(type(error).__name__, error, file=sys.stderr, flush=True)
        finally:
            os._exit(done)
    timer = threading.Timer(30, os.kill, (child, 9))
    timer.start()
    _child, status = os.waitpid(child, 0)
    timer.cancel()
    return os.waitstatus_to_exitcode(status) == 0


@needs_fork
@forks
def test_a_child_of_a_child(sky):
    for number in range(4):
        sky.files[f"sky/{number}.fits"] = image(number)
    assert value_of("s3://sky/0.fits") == [0]

    def child():
        first = value_of("s3://sky/1.fits") == [1]
        return first and in_a_child(lambda: value_of("s3://sky/2.fits") == [2])

    assert in_a_child(child)
    # Errors have the types of the copy of obstore that the child has loaded.
    with pytest.raises(FileNotFoundError):
        torchfits.read("s3://sky/none.fits")

    def none():
        try:
            torchfits.read("s3://sky/none.fits")
        except FileNotFoundError:
            return True
        return False

    assert in_a_child(none)
    assert value_of("s3://sky/3.fits") == [3]


@needs_fork
@forks
@pytest.mark.parametrize("has_memfd", [True, False])
def test_a_child_that_cannot_load_a_copy_says_what_to_do(sky, monkeypatch, has_memfd):
    from torchfits._sources import objstore

    sky.files["sky/a.fits"] = image(4)
    assert value_of("s3://sky/a.fits") == [4]
    if not has_memfd:
        monkeypatch.delattr(os, "memfd_create", raising=False)
        sky.files["sky/b.fits"] = image(5)
        assert in_a_child(lambda: value_of("s3://sky/b.fits") == [5])

    def refuse(*_args):
        raise OSError("no space for it")

    def child():
        objstore._posix.pwrite_all = refuse
        try:
            ObjectStoreSource("s3://sky/c.fits").stat()
        except RuntimeError as error:
            return "forkserver" in str(error) and "obstore" in sys.modules
        return False

    assert in_a_child(child)
