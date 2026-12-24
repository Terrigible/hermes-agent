"""The full-backup archive: compressed on several cores, still an ordinary zip, and clean after a failed member."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import threading
import zipfile
import zlib
from argparse import Namespace
from pathlib import Path

import pytest
from hypothesis import example, given, strategies as st

from hermes_cli import backup, backup_zip


def _text(size: int) -> bytes:
    """Compressible, not repetitive: what a session store or a JSON dump looks like to deflate."""
    rnd = random.Random(size)
    words = [f"{rnd.getrandbits(24):x}" for _ in range(2000)]
    out = " ".join(rnd.choice(words) for _ in range(size // 6)).encode()
    return (out * (size // len(out) + 1))[:size]


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_bytes(b"model: {}\n")
    monkeypatch.setattr(backup, "_collect_external_entries", lambda: ([], []))
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    return home


@pytest.mark.parametrize("automatic", [False, True])
def test_a_large_member_is_compressed_off_the_calling_thread(tmp_path, home, monkeypatch, automatic):
    large = _text(3_000_000)
    (home / "large.json").write_bytes(large)
    output = tmp_path / "backup.zip"
    threads: set[int] = set()
    compressobj = zlib.compressobj

    def recording(*args, **kwargs):
        threads.add(threading.get_ident())
        return compressobj(*args, **kwargs)

    monkeypatch.setattr(zlib, "compressobj", recording)
    if automatic:
        assert backup._write_full_zip_backup(output, home) == output
    else:
        assert backup._run_backup_locked(Namespace(output=str(output)), home)
    assert threads - {threading.get_ident()}, "one core compressed the whole archive"
    with zipfile.ZipFile(output) as archive:
        assert archive.read("large.json") == large
        assert archive.read("config.yaml") == b"model: {}\n"
        assert archive.getinfo("large.json").compress_type == zipfile.ZIP_DEFLATED


@pytest.mark.parametrize("cpus", [1, 8])
def test_every_member_is_compressed_at_level_4(tmp_path, home, monkeypatch, cpus):
    """The chosen trade of size for CPU, whichever path a host takes."""
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    (home / "large.json").write_bytes(_text(1_000_000))
    levels: set[int] = set()
    compressobj = zlib.compressobj

    def recording(level, *args, **kwargs):
        levels.add(level)
        return compressobj(level, *args, **kwargs)

    monkeypatch.setattr(zlib, "compressobj", recording)
    assert backup._run_backup_locked(Namespace(output=str(tmp_path / "backup.zip")), home)
    assert levels == {4}


def test_an_archive_needs_no_extra_threads(tmp_path, home, monkeypatch):
    """A container's pids limit refuses new threads; the backup is complete all the same."""
    large = _text(3_000_000)
    (home / "large.json").write_bytes(large)
    start = threading.Thread.start

    def refuse(thread):
        if thread.name.startswith("backup-deflate"):
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    output = tmp_path / "backup.zip"
    assert backup._run_backup_locked(Namespace(output=str(output)), home)
    with zipfile.ZipFile(output) as archive:
        assert archive.read("large.json") == large


@given(chunks=st.lists(st.binary(max_size=150), max_size=30), block=st.integers(1, 200))
@example(chunks=[], block=1)
@example(chunks=[b"a" * 64], block=64)
def test_blocks_join_into_one_deflate_stream(chunks, block):
    """The oracle is zlib's own reader: one stream that ends where the member ends."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backup_zip, "_BLOCK_BYTES", block)
        patch.setattr(backup_zip, "_HISTORY_BYTES", 48)
        workers = backup_zip._Workers(3)
        try:
            deflater = backup_zip._BlockDeflater(workers)
            stream = b"".join([*map(deflater.compress, chunks), deflater.flush()])
        finally:
            workers.close()
    reader = zlib.decompressobj(-zlib.MAX_WBITS)
    assert reader.decompress(stream) == b"".join(chunks)
    assert reader.eof and not reader.unused_data


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("size", [200_000, 3_000_000])
def test_a_disk_that_fills_up_mid_member_leaves_no_trace_of_it(tmp_path, home, size):
    """The staged database copy is removed right after its member fails, so there is room again and the run
    goes on over the half-written bytes. Every later member must be readable, and the failed one gone."""
    (home / "a-data.bin").write_bytes(os.urandom(size))
    (home / "z-last.txt").write_bytes(b"still backed up")
    output = tmp_path / "backup.zip"
    # A child process: the file-size limit stands in for the full disk and is process-wide.
    script = """
import resource, signal, sys
from argparse import Namespace
from pathlib import Path
from hermes_cli import backup
home, output, limit = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
backup._collect_external_entries = lambda: ([], [])
names = ["config.yaml", "a-data.bin", "z-last.txt"]
backup._iter_backup_files = lambda *args: [(home / name, Path(name)) for name in names]
write = backup._write_zip_file
def write_on_a_filling_disk(zf, path, arcname, *sandbox):
    if arcname != "a-data.bin":
        return write(zf, path, arcname, *sandbox)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
    try:
        write(zf, path, arcname)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
backup._write_zip_file = write_on_a_filling_disk
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
sys.exit(7 if not backup._run_backup_locked(Namespace(output=output), home) else 0)
"""
    child = subprocess.run([sys.executable, "-c", script, str(home), str(output), str(size // 2)],
                           env={**os.environ, "HERMES_HOME": str(home)}, capture_output=True, text=True, timeout=120,
                           check=False)
    assert child.returncode == 7, child.stdout + child.stderr  # written, and reported incomplete
    assert "a-data.bin" in child.stdout
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == ["config.yaml", "z-last.txt"]
        assert archive.read("z-last.txt") == b"still backed up"
    assert b"a-data.bin" not in output.read_bytes()


def test_a_plain_backup_does_not_load_the_routine_pausing_code(tmp_path, home):
    """Loading it costs about a second, and only ``--routines-paused`` uses it."""
    script = ("import sys; from argparse import Namespace; from pathlib import Path; from hermes_cli import backup\n"
              "assert backup._run_backup_locked(Namespace(output=sys.argv[2]), Path(sys.argv[1]))\n"
              "sys.exit('hermes_cli.backup_keep_host' in sys.modules)")
    child = subprocess.run([sys.executable, "-c", script, str(home), str(tmp_path / "backup.zip")],
                           env={**os.environ, "HERMES_HOME": str(home)}, capture_output=True, text=True, timeout=120,
                           check=False)
    assert child.returncode == 0, child.stdout + child.stderr
