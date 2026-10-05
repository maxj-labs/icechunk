from pathlib import Path

import numpy as np
import pytest

import icechunk as ic
import zarr

pytest.importorskip("zarr.abc.url_pipeline")

from icechunk.url_pipeline import (
    IcechunkURLPipelineAdapter,
    parse_icechunk_segment,
)
from zarr.errors import URLPipelineError
from zarr.registry import get_url_adapter
from zarr.storage import resolve_pipeline


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("", ({"branch": "main"}, "")),
        ("a", ({"branch": "main"}, "a")),
        ("/path/to/node/", ({"branch": "main"}, "path/to/node")),
        ("//branch.main/", ({"branch": "main"}, "")),
        ("//branch.a", ({"branch": "a"}, "")),
        ("//branch.my%20branch/x", ({"branch": "my branch"}, "x")),
        ("//tag.v5/path/to/node/", ({"tag": "v5"}, "path/to/node")),
        ("//tag.v1.0", ({"tag": "v1.0"}, "")),
        (
            "//FWWFQGAW742XMX0F5MF0/path/to/node/",
            ({"snapshot_id": "FWWFQGAW742XMX0F5MF0"}, "path/to/node"),
        ),
    ],
)
def test_parse_icechunk_segment(body: str, expected: tuple[dict[str, str], str]) -> None:
    assert parse_icechunk_segment(body) == expected


@pytest.mark.parametrize(
    "body",
    ["//main", "//branch.", "//tag.", "//fwwfqgaw742xmx0f5mf0", "//ABCDEFGHIJKLMNOPQRST"],
)
def test_parse_icechunk_segment_invalid(body: str) -> None:
    with pytest.raises(URLPipelineError, match="invalid icechunk ref"):
        parse_icechunk_segment(body)


def test_entry_point_registered() -> None:
    assert get_url_adapter("icechunk") is IcechunkURLPipelineAdapter


@pytest.fixture
def repo_url(tmp_path: Path) -> tuple[str, str]:
    """A repo with data 1 on tag v1 and data 2 on main; returns its URL and the v1 snapshot."""
    repo = ic.Repository.create(ic.local_filesystem_storage(str(tmp_path)))
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    root.create_group("a").create_array("b", shape=(3,), dtype="i4", fill_value=0)[:] = 1
    v1 = session.commit("v1")
    repo.create_tag("v1", v1)
    session = repo.writable_session("main")
    zarr.open_array(session.store, path="a/b")[:] = 2
    session.commit("v2")
    return f"file:{tmp_path}", v1


@pytest.mark.parametrize(
    ("segment", "value"),
    [
        ("icechunk:a/b", 2),
        ("icechunk", 2),
        ("icechunk://branch.main/a/b", 2),
        ("icechunk://tag.v1/a/b", 1),
        ("icechunk://{v1}/a/b", 1),
    ],
)
def test_open_array(repo_url: tuple[str, str], segment: str, value: int) -> None:
    url, v1 = repo_url
    url = f"{url}|{segment.format(v1=v1)}"
    path = "" if segment.endswith("a/b") else "a/b"
    array = zarr.open_array(url, path=path, mode="r")
    np.testing.assert_array_equal(array[:], value)


def test_open_group_residual_path(repo_url: tuple[str, str]) -> None:
    url, _ = repo_url
    group = zarr.open_group(f"{url}|icechunk://tag.v1/a", mode="r")
    assert list(group.array_keys()) == ["b"]
    assert group.store.read_only


@pytest.mark.parametrize("mode", ["w", "w-", "r+"])
def test_write_modes_rejected(repo_url: tuple[str, str], mode: str) -> None:
    url, _ = repo_url
    with pytest.raises(URLPipelineError, match="read-only"):
        zarr.open_group(f"{url}|icechunk:", mode=mode)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("url", "match"),
    [
        ("memory:|icechunk:", "does not support the 'memory' root"),
        ("file:relative/repo|icechunk:", "absolute local path"),
        ("s3://bucket/repo?region=x|icechunk:", "does not support a query"),
    ],
)
def test_invalid_roots(url: str, match: str) -> None:
    with pytest.raises(URLPipelineError, match=match):
        zarr.open_group(url, mode="r")


async def test_must_follow_root() -> None:
    # zarr.open only routes pipelines whose adapters are all registered, so
    # resolve directly to reach the adapter with an unregistered zip: segment
    with pytest.raises(URLPipelineError, match="must directly follow the root"):
        await resolve_pipeline("file:/tmp/x.zip|zip:|icechunk:", mode="r")
