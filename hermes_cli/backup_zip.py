"""The zip a full backup writes: ordinary deflate members, compressed on several cores.

Deflate is most of a backup's time, and ``zipfile`` runs it on one core. Here a large member is cut
into blocks that worker threads deflate at the same time (zlib releases the GIL). Each block is primed
with the 32 KiB before it and ends on a byte boundary, so the blocks joined in order are one ordinary
deflate stream: any zip reader restores it, and it is about 0.02% larger than a single-core one.
"""
import os
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

# Of the one-core and the several-core path alike. Level 6 costs about 70% more CPU for an archive 3% smaller.
_LEVEL = 4
_BLOCK_BYTES = 256 * 1024
_HISTORY_BYTES = 32 * 1024  # how far back deflate can refer
_MAX_WORKERS = 4


def _compression_workers() -> int:
    """At most half the CPUs this process may use: a nightly backup runs beside a live gateway."""
    return min(_MAX_WORKERS, (getattr(os, "process_cpu_count", os.cpu_count)() or 1) // 2)


def _deflate_block(data: bytes, history: bytes, *, last: bool) -> bytes:
    """One block of a raw deflate stream whose preceding bytes were *history*."""
    engine = zlib.compressobj(_LEVEL, zlib.DEFLATED, -zlib.MAX_WBITS, zdict=history)
    return engine.compress(data) + engine.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)


class _Workers:
    """The threads one archive compresses on."""

    def __init__(self, count: int) -> None:
        self.max_in_flight = 2 * count
        self._pool: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(count, thread_name_prefix="backup-deflate")

    def start(self, job: Callable[[], bytes]) -> Callable[[], bytes]:
        """Hand *job* to a worker; the callable returned waits for its result."""
        if self._pool is None:
            return job
        try:
            return self._pool.submit(job).result
        except RuntimeError:
            # No thread to be had (a container's pids limit). The refused pool still queues what it is given,
            # so it is dropped: this job and the later ones run on the caller, when their turn comes.
            self._pool.shutdown(wait=False)
            self._pool = None
            return job

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)


class _BlockDeflater:
    """Stands in for the ``zlib.compressobj`` of one zip member.

    At most two blocks per worker are in flight, so memory stays at a few MiB whatever the member's
    size. A member smaller than one block never leaves the calling thread.
    """

    def __init__(self, workers: _Workers) -> None:
        self._workers = workers
        self._in_flight: deque[Callable[[], bytes]] = deque()
        self._buffer = bytearray()
        self._history = b""

    def compress(self, data) -> bytes:
        self._buffer += data
        if len(self._buffer) < _BLOCK_BYTES:
            return b""
        block = bytes(self._buffer)
        self._buffer.clear()
        self._in_flight.append(self._workers.start(partial(_deflate_block, block, self._history, last=False)))
        self._history = block[-_HISTORY_BYTES:]
        return self._in_flight.popleft()() if len(self._in_flight) > self._workers.max_in_flight else b""

    def flush(self) -> bytes:
        last = _deflate_block(bytes(self._buffer), self._history, last=True)
        return b"".join([*(result() for result in self._in_flight), last])


class BackupZipFile(zipfile.ZipFile):
    """A new deflate archive at *path*. Closing it cuts off whatever a failed write left past the last
    complete member, so the archive always ends with its own directory."""

    _workers: Optional[_Workers] = None

    def __init__(self, path: Path) -> None:
        super().__init__(path, "w", zipfile.ZIP_DEFLATED, compresslevel=_LEVEL)
        count = _compression_workers()
        if count > 1:
            self._workers = _Workers(count)

    def open(self, name, mode="r", pwd=None, *, force_zip64=False) -> Any:
        member: Any = super().open(name, mode, pwd, force_zip64=force_zip64)
        if mode == "w" and self._workers is not None:
            # zipfile has no public hook for the compressor. It still owns the CRC, the sizes and the
            # headers, so a Python that renames this attribute writes the same members on one core.
            member._compressor = _BlockDeflater(self._workers)
        return member

    def close(self) -> None:
        try:
            if self.fp is not None:
                self.fp.truncate(self.start_dir)
        finally:
            try:
                super().close()
            finally:
                if self._workers is not None:
                    self._workers.close()


def _discard_failed_zip_members(zf: zipfile.ZipFile, filelist_len: int, offset: int) -> None:
    """Drop the member(s) created by a failed write, both from the central directory and the file.

    ZipFile.write finalizes its destination member while unwinding a source-read
    failure, so the partial bytes can otherwise become a CRC-valid archive member.
    A full disk can fail that finalizing too, and then the bytes are in the file but
    not in the file list. Either way they are the tail of the file from *offset*, where
    the failed write began: rewind start_dir so later members overwrite them, and
    truncate, because leaving a valid local header would still expose a ghost member to
    streaming readers. Rebuilding NameToInfo from the surviving file list also restores
    the previous entry when a duplicate name failed.
    """
    zf.start_dir = offset
    del zf.filelist[filelist_len:]
    zf.NameToInfo.clear()
    zf.NameToInfo.update((info.filename, info) for info in zf.filelist)
    with suppress(OSError):  # still no room to flush what the write buffered; BackupZipFile.close() truncates again
        zf.fp.seek(offset)
        zf.fp.truncate()


def _write_zip_file(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    """Write one member while keeping a failed partial write out of the central directory."""
    filelist_len, offset = len(zf.filelist), zf.start_dir
    try:
        zf.write(path, arcname=arcname)
    except Exception:
        _discard_failed_zip_members(zf, filelist_len, offset)
        raise
