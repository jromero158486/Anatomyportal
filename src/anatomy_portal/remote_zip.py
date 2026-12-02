"""Read members of a remote ZIP over HTTP range requests without downloading the archive."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

DEFAULT_BLOCK = 1 << 20


class DownloadCapExceededError(RuntimeError):
    pass


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests, with a byte budget."""

    def __init__(
        self,
        url: str,
        client: httpx.Client,
        *,
        max_bytes: int,
        block_size: int = DEFAULT_BLOCK,
    ) -> None:
        super().__init__()
        self.url = url
        self._client = client
        self._block = block_size
        self.max_bytes = max_bytes
        self.bytes_downloaded = 0
        self._pos = 0
        self._buf_start = 0
        self._buf = b""
        head = client.get(url, headers={"Range": "bytes=0-0"})
        if head.status_code != 206:
            raise RuntimeError(f"server does not honour Range requests (HTTP {head.status_code})")
        content_range = head.headers.get("content-range", "")
        self.size = int(content_range.rsplit("/", 1)[-1])
        self.bytes_downloaded += len(head.content)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        return self._pos

    def _fetch(self, start: int, end: int) -> bytes:
        if self.bytes_downloaded + (end - start) > self.max_bytes:
            raise DownloadCapExceededError(
                f"download cap of {self.max_bytes} bytes would be exceeded "
                f"({self.bytes_downloaded} already downloaded, {end - start} requested)"
            )
        resp = self._client.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        if resp.status_code != 206:
            raise RuntimeError(f"range request failed (HTTP {resp.status_code})")
        data = resp.content
        self.bytes_downloaded += len(data)
        return data

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        end = self.size if size is None or size < 0 else min(self.size, self._pos + size)
        buf_end = self._buf_start + len(self._buf)
        if self._buf_start <= self._pos and end <= buf_end:
            out = self._buf[self._pos - self._buf_start : end - self._buf_start]
        else:
            # Reuse the buffered prefix and only fetch the bytes that are missing.
            cached = b""
            if self._buf_start <= self._pos < buf_end:
                cached = self._buf[self._pos - self._buf_start :]
            fetch_start = self._pos + len(cached)
            fetch_end = min(self.size, max(end, fetch_start + self._block))
            self._buf = cached + self._fetch(fetch_start, fetch_end)
            self._buf_start = self._pos
            out = self._buf[: end - self._pos]
        self._pos += len(out)
        return out

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


@contextmanager
def open_remote_zip(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> Iterator[tuple[zipfile.ZipFile, HTTPRangeFile]]:
    with httpx.Client(follow_redirects=True, timeout=timeout, transport=transport) as client:
        raw = HTTPRangeFile(url, client, max_bytes=max_bytes)
        with zipfile.ZipFile(raw) as zf:
            yield zf, raw


def extract_members(zf: zipfile.ZipFile, names: list[str], out_dir: Path) -> list[Path]:
    """Extract members, refusing paths that would escape out_dir."""
    out_dir = out_dir.resolve()
    written: list[Path] = []
    # Archive order keeps reads sequential, so one read-ahead block serves several small members.
    for name in sorted(names, key=lambda n: zf.getinfo(n).header_offset):
        target = (out_dir / name).resolve()
        if not target.is_relative_to(out_dir):
            raise ValueError(f"unsafe member path: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with zf.open(name) as src, tmp.open("wb") as dst:
            while chunk := src.read(DEFAULT_BLOCK):
                dst.write(chunk)
        tmp.replace(target)
        written.append(target)
    return written
