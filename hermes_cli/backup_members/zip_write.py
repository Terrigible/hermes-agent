"""Add one file to an archive."""

from __future__ import annotations

import zipfile
from contextlib import suppress
from pathlib import Path

from hermes_cli.backup_members.sandbox import SandboxLocation, add_sandbox_file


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


def _write_zip_file(zf: zipfile.ZipFile, path: Path, arcname: str, sandbox: SandboxLocation | None = None) -> None:
    """Write one member while keeping a failed partial write out of the central directory."""
    filelist_len, offset = len(zf.filelist), zf.start_dir
    try:
        if sandbox:
            add_sandbox_file(zf, sandbox, arcname)
        else:
            zf.write(path, arcname=arcname)
    except Exception:
        _discard_failed_zip_members(zf, filelist_len, offset)
        raise
