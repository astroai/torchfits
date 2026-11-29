# Remote sources and caching

torchfits reads FITS files from HTTP(S) archives, VOSpace, object stores
(S3 and S3-compatible endpoints such as MinIO, Ceph or CANFAR/Arbutus object
storage, Google Cloud Storage, Azure Blob) and shared filesystems (`$PROJECT`,
Lustre, GPFS, CephFS, CANFAR `/arc`). Datasets fetch remote files into a disk
cache on first use; `torchfits.stage()` fetches a whole working set to fast
node-local storage before training starts.

| Source | Written as | Backend | Credentials |
|---|---|---|---|
| HTTP(S) | `https://host/path.fits` | torchfits' own client (SSRF-guarded) | `TORCHFITS_HTTP_AUTHORIZATION` / `TORCHFITS_HTTP_TOKEN`, or a presigned URL |
| VOSpace | `vos:user/path.fits`, `vault:path.fits`, `vos://...` | the optional `vos` client | the `vos` client's certificate / token |
| S3, S3-compatible | `s3://bucket/key.fits` | `obstore` (`pip install 'torchfits[cloud]'`) | `AWS_*` environment, instance role, web identity |
| Google Cloud Storage | `gs://bucket/key.fits` | `obstore` | `GOOGLE_APPLICATION_CREDENTIALS`, workload identity |
| Azure Blob / ADLS | `az://container/key.fits`, `abfss://...` | `obstore` | `AZURE_STORAGE_*` environment, managed identity |
| Filesystem | `/arc/projects/x/a.fits`, `file:///...` | `copy_file_range` / `sendfile`, parallel streams | file permissions |

Public and presigned object-store HTTPS URLs need no extra package: they go
through the HTTP client.

---

## Quick start

```python
import torchfits
from torchfits.data import FitsImageDataset, make_loader

urls = [f"s3://survey/tiles/{i:05d}.fits" for i in range(1000)]

# Fetch on first use (each DataLoader worker reads the cached copy) ...
ds = FitsImageDataset(urls)

# ... or stage the whole working set before the first epoch.
loader = make_loader(ds, batch_size=64, num_workers=8, stage=True)

# The same, explicitly: 16 transfers at a time, pinned against eviction.
staged = torchfits.stage(urls, workers=16, pin=True, manifest="staged.json")
local_paths = list(staged)  # staged.mapping[url] for one source
```

From the shell: `torchfits cache stage @files.txt -j 16 --pin` (see
[`torchfits cache`](cli.md#cache)).

---

## `stage()`

```python
torchfits.stage(
    sources,
    to=None,
    *,
    workers=32,
    pin=False,
    refresh=False,
    manifest=None,
    progress=None,
    cleanup=False,
    decode=False,
)
```

Fetches remote URLs and copies filesystem paths (a directory stands for
every file under it) to local storage in parallel, and returns a
`StageResult`: the list of local paths, in source order with duplicates
once. Every transfer is the
cache's own: one fetch per node under a file lock, retried on transient
failures, proven complete and `DATASUM`-checked before it becomes visible.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `sources` | `str`, path, or iterable of them | *(required)* | URLs (`http(s)://`, `vos:`, `vault:`, `s3://`, `gs://`, `az://`) or filesystem paths; a directory stages every file under it |
| `to` | `str`, path or `None` | `None` | Staging directory. `None` uses the cache: the node-local tier when one is detected, else the shared cache, so datasets over the same URLs hit the staged copies. With a directory, pass it as the dataset's `cache_dir` too, or use the returned paths |
| `workers` | `int` | `32` | Concurrent remote transfers (small remote files are latency-bound); large objects are also split into parallel parts, at most 32 in flight per process. A remote file of 1 MiB or less is fetched into memory under its entry lock and promoted by the calling thread. Filesystem copies of 4 MiB or more run up to four side by side, smaller ones one at a time (a very large file as parallel in-kernel streams) |
| `pin` | `bool` | `False` | Pin the entries: the cache budget never evicts them |
| `refresh` | `bool` | `False` | Revalidate cache hits against the source version (one metadata request each) and fetch changed sources again. Filesystem sources are always revalidated |
| `manifest` | path, `True` or `None` | `None` | Write a JSON manifest (source with credentials redacted, local path, size, version, `DATASUM` result, fetched or cached, pinned); `True` writes `torchfits-manifest.json` in the staging directory |
| `progress` | callable or `None` | `None` | Called with a `StageProgress` after each source finishes |
| `cleanup` | `bool` | `False` | Remove the files this call fetched when the result's `with` block exits, or at interpreter exit otherwise (job-scoped staging). Entries that were already cached are never removed |
| `decode` | `bool` | `False` | Reserved for decoded cache layouts; anything but `False` raises `NotImplementedError` |

**Returns:** `StageResult`, a `list` of local paths in source order;
`result.mapping[source]` is one source's local path; `fetched` lists the
sources this call transferred,
`bytes_fetched` their size, `seconds` the wall time, `manifest` the manifest
path. `cleanup()` removes what this call fetched.

**Raises:** after every transfer has finished, the first failure (an
`OSError` such as `FileNotFoundError`, `PermissionError`, or one of the cache
errors below) with a note counting the others; its `failures` attribute maps
each failed source to its exception and `stage_result` holds what did stage.

`StageProgress` fields: `done`, `total`, `source` (redacted), `path` (`None`
on failure), `fetched`, `bytes_done` (bytes this call transferred so far),
`error`.

```python
def report(p):
    print(f"[{p.done}/{p.total}] {p.bytes_done / 2**30:.1f} GiB {p.source}")


with torchfits.stage(urls, to="/tmp/job", cleanup=True, progress=report) as staged:
    train(staged)
# files fetched by this call are gone here
```

In a multi-rank job every rank may call `stage()` on the same list: ranks on
one node start at different offsets (`LOCAL_RANK`, `SLURM_LOCALID`), each
file is fetched once per node, and the others wait for it and reuse it.

`make_loader(ds, stage=True)` stages `ds.files` (pinned) before the first
epoch and points the dataset at the local copies: remote URLs go to the cache
(or the dataset's `cache_dir`), and filesystem paths are copied when a
node-local tier is detected. `stage="/path/to/nvme"` stages every file into
that directory.

Without staging, a dataset over remote URLs fetches each file on first
access and prefetches the next ones in the background: 16 ahead, or 64 once
the files turn out to be small (1 MiB or less, where the link's latency
rather than its bandwidth sets the pace), at most 64 transfers per process.
HTTP(S) files reuse keep-alive connections (no TCP/TLS handshake per file),
each still dialled at the addresses the SSRF guard checked.

---

## Cache layout and tiers

The *shared* tier is `TORCHFITS_REMOTE_CACHE`, or `remote/` under
`TORCHFITS_CACHE_DIR` (default `~/.cache/torchfits`). Point it at a project
filesystem on a cluster (`TORCHFITS_CACHE_DIR=$PROJECT/torchfits-cache`) so
every job and node reuses what one of them fetched.

The *node-local* tier is the fast copy reads come from:

| Detected from | Local tier directory |
|---|---|
| `TORCHFITS_LOCAL_CACHE=/path` | that path (`off` disables the tier) |
| `$SLURM_TMPDIR` (Slurm, e.g. the Alliance clusters) | `$SLURM_TMPDIR/torchfits-cache` |
| `$TMPDIR` inside a PBS, LSF or SGE job | `$TMPDIR/torchfits-cache` |
| CANFAR session (`/arc` mounted, `/scratch` writable) | `/scratch/torchfits-cache` |

Cloud instance NVMe has no portable marker: set
`TORCHFITS_LOCAL_CACHE=/mnt/nvme/torchfits-cache` (or wherever the instance
disk is mounted). With a local tier, a miss is fetched once into the shared
tier and copied to the local one; a shared-tier hit is only copied. Without
one, the shared tier is read directly. A dataset's explicit `cache_dir=` is a
single directory with neither tiers nor budget.

Each tier holds flat entries named `<sha256(uri)[:32]><suffix>`, keyed by the
source URI without credentials or URL signatures (a re-signed presigned URL
hits the same entry). Beside each entry, a hidden `.<entry>.json` records the
source URI, the version fetched (size plus ETag, `Last-Modified`, VOSpace MD5,
or the file's device, inode, size and mtime), the fetch time, the `DATASUM`
result and the pin flag; its modification time is the entry's last use.
Filesystem sources are revalidated on every use (one `stat`); remote entries
are trusted until `stage(..., refresh=True)`.

## Budget, pinning, offline

```python
import torchfits

torchfits.cache.set_cache_policy(max_bytes="500G")  # per tier
torchfits.cache.set_cache_policy(local_dir="/mnt/nvme/torchfits-cache")
torchfits.cache.set_cache_policy(offline=True)  # cache only, never fetch
```

`set_cache_policy(*, max_bytes, local_dir, offline, verify)` sets the
matching environment variables (`TORCHFITS_CACHE_MAX_BYTES`,
`TORCHFITS_LOCAL_CACHE`, `TORCHFITS_OFFLINE`, `TORCHFITS_CACHE_VERIFY`) for
this process and every worker or subprocess it starts; an omitted argument is
left unchanged and `None` restores the default (`local_dir=False` disables the
local tier).

- **Budget.** After each fetch, the least recently used unpinned entries of
  that tier are evicted until it fits `TORCHFITS_CACHE_MAX_BYTES`. Entries
  being fetched are never evicted. A reader that already opened an evicted
  file keeps reading it; pin a working set (`stage(pin=True)`,
  `torchfits cache pin`) so eviction never removes it from under a job.
- **Full disk.** `ENOSPC`/`EDQUOT` during a fetch removes the partial file,
  evicts least recently used entries and retries once; then it raises
  `torchfits.cache.CacheFullError`.
- **Offline.** With `TORCHFITS_OFFLINE=1`, cached entries are served (a
  shared-tier hit is still copied to an empty local tier), and any fetch --
  dataset, `stage()`, `torchfits.read()` of a URL, `torchfits probe` -- raises
  `torchfits.cache.OfflineError` instead of touching the network.

## Observability

`torchfits.cache.get_cache_stats()` adds this process's remote-cache
counters to the I/O statistics: `remote_hits`, `remote_fetches`,
`remote_bytes_fetched`, `remote_fetch_seconds`, `remote_retries`,
`remote_errors` and `remote_evictions`. Retries and evictions are also logged
at `WARNING`/`INFO` on the `torchfits.cache` logger.

## Integrity and failures

A transfer writes `<entry>.partial` (host-qualified on the shared tier) under
an exclusive `flock` on the entry, then promotes it with an atomic rename only
once it is proven complete: the transfer length matched (Content-Length,
Content-Range, object size, file size), every HDU its headers declare is
present, and every `DATASUM` in the file matches its data. A body that fails
is never cached; a `DATASUM` mismatch raises `torchfits.cache.IntegrityError`
(`TORCHFITS_CACHE_VERIFY=0` skips that check). A process killed at any point
leaves the previous state or a resumable partial file, never a corrupt entry.
Like torchfits' writes, a promoted file is atomic but not synced to disk
unless `TORCHFITS_FSYNC=1`; after a power loss, `torchfits cache verify
--remove` drops anything the crash cut short.

Dropped connections, timeouts, HTTP 408/429/5xx and object-store throttling
are retried `TORCHFITS_FETCH_RETRIES` times (default 3) with exponential
backoff and full jitter, honouring `Retry-After`; HTTP and object-store
transfers resume from the partial file (`If-Range` / `If-Match` on the ETag,
so a changed source restarts instead of mixing versions). Missing objects,
`401`/`403` (including expired credentials) and other client errors fail at
once with `FileNotFoundError` or `PermissionError`.

## Object stores

Install the extra and configure the store the way its own tools are
configured; torchfits passes nothing but the bucket to `obstore`.

```bash
pip install 'torchfits[cloud]'

# AWS S3: keys, a profile's exported keys, an instance role, or web identity
export AWS_REGION=us-west-2
# S3-compatible endpoints (MinIO, Ceph RGW, CANFAR/Arbutus object storage)
export AWS_ENDPOINT_URL=https://object-arbutus.cloud.computecanada.ca
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...
# public buckets: no credentials, unsigned requests
export AWS_SKIP_SIGNATURE=true
# plain-HTTP endpoints (a local MinIO) must be allowed explicitly
export AWS_ALLOW_HTTP=true

# Google Cloud Storage / Azure
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/key.json
export AZURE_STORAGE_ACCOUNT_NAME=...  AZURE_STORAGE_ACCOUNT_KEY=...
```

Objects of 32 MiB or more are fetched as concurrent 16 MiB Range GETs pinned
to the object's ETag; smaller ones stream, and one of 1 MiB or less is read
in a single request. Credentials changed in the
environment (rotated keys, a refreshed session token) are picked up on the
next fetch.

## Shared filesystems

A filesystem path given to `stage()` (or to a dataset staged with
`make_loader(stage=...)`) is copied with `copy_file_range` (in-kernel, and
server-side where the filesystem supports it), falling back to `sendfile` and
then to large `pread`/`pwrite` buffers; files of 256 MiB or more are copied as
four concurrent 64 MiB streams, files of 4 MiB or more up to four at a time,
and files of 1 MiB or less in one read and one write. The copy is rejected
and retried if the file changes while it is being copied.

## Security

- **HTTP** keeps the SSRF guard: every hop (redirects included) must resolve
  to public addresses and is dialled at exactly those addresses;
  credential headers are dropped on a cross-origin redirect.
- **Local test servers.** `TORCHFITS_ALLOW_PRIVATE_HOSTS=1` lets the guard
  pass loopback and private addresses for tests and benchmarks against a
  local server; it warns when used and must not be set in production.
- **Secrets stay out of cache paths, sidecars, manifests, logs and error
  messages.** Cache keys drop URL user-info and signature/token query
  parameters (`X-Amz-*`, `X-Goog-*`, Azure SAS `sig` and its companions,
  `token`, `access_token`, ...); logs and errors show them as `***`, and the
  values of credential environment variables (`AWS_SECRET_ACCESS_KEY`,
  `AWS_SESSION_TOKEN`, `TORCHFITS_HTTP_TOKEN`, ...) are scrubbed from any
  message a backend returns.
- **Credential scopes.** torchfits only reads: give it read-only credentials
  scoped to the buckets or prefixes it needs (`s3:GetObject` plus
  `s3:ListBucket` if you list; GCS `roles/storage.objectViewer`; an Azure SAS
  with `r` permission or the Storage Blob Data Reader role). Prefer instance
  roles, workload identity or short-lived session tokens over long-lived keys,
  and presigned URLs for sharing a few objects. Never put credentials in a
  URL's user-info; use the environment.
- **Endpoints come from the operator.** Object-store endpoints are set by
  environment, not by the URL, so the SSRF guard does not apply to them.
