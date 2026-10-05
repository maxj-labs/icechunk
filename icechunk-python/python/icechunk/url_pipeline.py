"""
`icechunk:` adapter for zarr URL pipelines (https://github.com/jbms/url-pipeline).

Lets an Icechunk repository be addressed by a single string, e.g.

    s3://bucket/repo/|icechunk:
    s3+https://data.source.coop/bucket/repo/|icechunk://tag.v1/path/to/group

The adapter is registered under the `zarr.url_adapters` entry-point group, so
zarr loads it the first time it resolves a pipeline containing `icechunk:`.
The syntax follows the `icechunk:` scheme of the URL pipeline specification:
`//branch.NAME`, `//tag.NAME` or `//SNAPSHOT_ID` select a ref (default: the
`main` branch) and the rest of the segment is a path within the repository.

`storage_options` are passed to the Icechunk storage constructor of the root
sub-URL (e.g. `{"anonymous": True}` for `s3_storage`), except for two keys
the adapter consumes itself:

- `icechunk_config`: a `RepositoryConfig` for `Repository.open`
- `icechunk_authorize_virtual_chunk_access`: the mapping of the same name
  for `Repository.open`

Pipelines open read-only sessions; write through the Icechunk API instead,
since writes need a commit.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote, urlsplit

from icechunk.repository import Repository
from icechunk.storage import (
    Storage,
    gcs_storage,
    http_storage,
    local_filesystem_storage,
    s3_storage,
)
from zarr.abc.url_pipeline import (
    AdapterResolution,
    PipelineContext,
    PipelineSegment,
    URLPipelineAdapter,
)
from zarr.errors import URLPipelineError

__all__ = ["IcechunkURLPipelineAdapter", "parse_icechunk_segment"]

# 20 characters of Crockford base32
_SNAPSHOT_ID_RE = re.compile(r"[0-9A-HJKMNP-TV-Z]{20}")
_WRITE_MODES = ("w", "w-", "r+")


def parse_icechunk_segment(body: str) -> tuple[dict[str, str], str]:
    """
    Parse the body of an `icechunk:` segment.

    Returns the keyword arguments for `Repository.readonly_session` and the
    path of the addressed node within the repository.

    Examples
    --------
    >>> parse_icechunk_segment("")
    ({'branch': 'main'}, '')
    >>> parse_icechunk_segment("//tag.v1/path/to/node/")
    ({'tag': 'v1'}, 'path/to/node')
    """
    if not body.startswith("//"):
        return {"branch": "main"}, unquote(body.strip("/"))
    ref, _, path = body[2:].partition("/")
    ref = unquote(ref)
    if ref.startswith("branch.") and len(ref) > len("branch."):
        ref_kwargs = {"branch": ref.removeprefix("branch.")}
    elif ref.startswith("tag.") and len(ref) > len("tag."):
        ref_kwargs = {"tag": ref.removeprefix("tag.")}
    elif _SNAPSHOT_ID_RE.fullmatch(ref):
        ref_kwargs = {"snapshot_id": ref}
    else:
        raise URLPipelineError(
            f"invalid icechunk ref {ref!r}: expected 'branch.NAME', 'tag.NAME' "
            "or a 20-character snapshot ID"
        )
    return ref_kwargs, unquote(path.strip("/"))


def _storage_from_root(root: PipelineSegment, options: dict[str, Any]) -> Storage:
    if root.query is not None:
        raise URLPipelineError(f"icechunk: does not support a query in {root.raw!r}")
    url = urlsplit(root.raw)
    path = url.path.strip("/")
    if root.scheme == "s3":
        return s3_storage(bucket=url.netloc, prefix=path, **options)
    if root.scheme in ("s3+http", "s3+https"):
        # ponytail: takes the first path component as the bucket (path-style
        # endpoint); the spec also allows single-bucket endpoints, which would
        # need a probing LIST to tell apart.
        bucket, _, prefix = path.partition("/")
        return s3_storage(
            bucket=bucket,
            prefix=prefix,
            endpoint_url=f"{root.scheme.removeprefix('s3+')}://{url.netloc}",
            allow_http=root.scheme == "s3+http",
            force_path_style=True,
            **options,
        )
    if root.scheme == "gs":
        return gcs_storage(bucket=url.netloc, prefix=path, **options)
    if root.scheme in ("http", "https"):
        return http_storage(root.raw, **options)
    if root.scheme == "file":
        if url.netloc not in ("", "localhost") or not url.path.startswith("/"):
            raise URLPipelineError(
                f"'file:' roots must carry an absolute local path: {root.raw!r}"
            )
        return local_filesystem_storage(url.path)
    raise URLPipelineError(
        f"icechunk: does not support the {root.scheme!r} root in {root.raw!r}; "
        "supported roots are file:, s3:, s3+http(s):, gs: and http(s):"
    )


class IcechunkURLPipelineAdapter(URLPipelineAdapter):
    """Resolves `...|icechunk:` segments to a read-only `IcechunkStore`."""

    @classmethod
    async def open_pipeline_segment(
        cls, segment: PipelineSegment, context: PipelineContext
    ) -> AdapterResolution:
        # Icechunk does its own I/O, so the adapter consumes the root sub-URL
        # itself rather than resolving it into a zarr store.
        if len(context.preceding) != 1:
            raise URLPipelineError(
                "icechunk: must directly follow the root sub-URL of the "
                f"repository, got {context.preceding_url!r}"
            )
        if context.mode in _WRITE_MODES:
            raise URLPipelineError(
                f"icechunk: URL pipelines are read-only, got mode {context.mode!r}; "
                "write through the Icechunk API, which commits the changes"
            )
        if segment.query is not None:
            raise URLPipelineError(
                f"icechunk: does not support a query in {segment.raw!r}"
            )
        ref_kwargs, path = parse_icechunk_segment(segment.body)

        options = dict(context.storage_options or {})
        config = options.pop("icechunk_config", None)
        authorize = options.pop("icechunk_authorize_virtual_chunk_access", None)
        storage = _storage_from_root(context.preceding[0], options)

        repo = await Repository.open_async(
            storage, config=config, authorize_virtual_chunk_access=authorize
        )
        session = await repo.readonly_session_async(
            ref_kwargs.get("branch"),
            tag=ref_kwargs.get("tag"),
            snapshot_id=ref_kwargs.get("snapshot_id"),
        )
        return AdapterResolution(store=session.store, path=path)
