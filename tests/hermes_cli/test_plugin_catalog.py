"""Plugin catalog contracts (hermes_cli/plugin_catalog.py): the in-tree seed is valid, bad entries are
skipped not raised, kill-list matching is name-or-repo, and the live catalog degrades to in-tree."""

from __future__ import annotations

import json
import os
import shutil
import subprocess as sp
import time
from pathlib import Path

import pytest

import hermes_yaml as yaml

from hermes_cli import plugin_catalog as pc

SHA = "38fe0fb53eff98d477f807432e965429e665ca33"


def _entry(name="good-plugin", **over):
    data = {"name": name, "repo": "https://github.com/owner/repo", "sha": SHA, "description": "d",
            "maintainer": "owner", "tier": "community", "capabilities": {"provides_tools": ["t1"]}}
    data.update(over)
    return data


def test_shipped_catalog_entries_are_all_valid_and_pinned():
    """Every file in plugin-catalog/ (minus removed.yaml) must parse — a dropped entry is a silent
    shipping regression the admission CI only catches on changed files."""
    root = pc.get_catalog_dir()
    files = [p for p in root.glob("*.yaml") if p.name != "removed.yaml"]
    entries = pc.load_catalog()
    assert len({e.name for e in entries}) == len(entries) == len(files) >= 1
    assert all(pc._SHA_RE.match(e.sha) and e.repo.startswith("https://") for e in entries)
    assert all(e.install_identifier.startswith(e.repo) for e in entries)



def test_verified_tier_survives_load_and_unknown_tier_is_rejected(tmp_path):
    """``tier`` is official/verified/community (Nous-granted badges); anything else skips the entry."""
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("vendor", tier="verified")))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("bogus", tier="platinum")))
    assert {e.name: e.tier for e in pc.load_catalog(tmp_path)} == {"vendor": "verified"}

def test_category_defaults_to_other_and_unknown_category_is_rejected(tmp_path):
    """``category`` is the browse shelf: absent → ``desktop``; a value outside CATALOG_CATEGORIES is an
    invalid entry (skipped with a warning) so a typo cannot create a phantom shelf on the site."""
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("no-cat")))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("mem", category="memory")))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(_entry("typo", category="memmory")))
    entries = {e.name: e for e in pc.load_catalog(tmp_path)}
    assert set(entries) == {"no-cat", "mem"}
    assert entries["no-cat"].category == "desktop" and entries["mem"].category == "memory"
    assert entries["mem"].to_dict()["category"] == "memory"


def test_version_and_image_are_cosmetic_and_offhost_images_are_dropped(tmp_path):
    """``version``/``image`` label the pin, they never gate it: a bad value is dropped with a warning and
    the entry survives; an image off GitHub is dropped because the Desktop browser must never fetch
    from third-party hosts."""
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("labelled", version="1.4.0", image="https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png")))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("offhost", version="1.4.0 beta", image="https://evil.example/x.png")))
    entries = {e.name: e for e in pc.load_catalog(tmp_path)}
    assert set(entries) == {"labelled", "offhost"}
    assert entries["labelled"].version == "1.4.0" and entries["labelled"].image == "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png"
    assert entries["offhost"].version == "" and entries["offhost"].image == ""
    assert entries["labelled"].to_dict()["version"] == "1.4.0"


def test_non_https_docs_url_is_dropped_on_load_and_live_parse(tmp_path):
    """docs_url becomes the dashboard's docs <a href>; the live catalog JSON is raw mappings the client
    re-validates, so a javascript:/data: value must be dropped here (the entry itself survives)."""
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("scripted", docs_url="javascript:alert(document.domain)")))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("linked", docs_url="https://example.com/docs")))
    entries = {e.name: e for e in pc.load_catalog(tmp_path)}
    assert entries["scripted"].docs_url == "" and entries["scripted"].to_dict()["docs_url"] == ""
    assert entries["linked"].docs_url == "https://example.com/docs"
    for bad in ("data:text/html,<script>alert(1)</script>", " JavaScript:alert(1)", "http://example.com/docs", "https://["):
        entry = pc.entry_from_mapping(_entry("live", docs_url=bad), "live#0")
        assert entry is not None and entry.docs_url == ""


def test_screenshots_and_readme_are_parsed_and_readme_defaults_on(tmp_path):
    shot = "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/docs/1.png"
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("paged", screenshots=[shot, "https://evil.example/x.png"], readme=True)))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("plain", readme=False)))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(_entry("bare")))
    entries = {e.name: e for e in pc.load_catalog(tmp_path)}
    assert entries["paged"].screenshots == [shot] and entries["paged"].readme is True
    assert entries["plain"].screenshots == [] and entries["plain"].readme is False
    assert entries["bare"].readme is True
    assert entries["paged"].to_dict()["screenshots"] == [shot] and entries["paged"].to_dict()["readme"] is True


def test_invalid_entries_are_skipped_not_raised(tmp_path):
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(_entry("ok", description="café")), encoding="utf-8-sig")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(_entry("short-sha", sha="abc123")))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(_entry("http-repo", repo="http://x/y")))
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(_entry("Bad Name")))
    (tmp_path / "e.yaml").write_text("- not\n- a mapping\n")
    entries = pc.load_catalog(tmp_path)
    assert [e.name for e in entries] == ["ok"]
    assert entries[0].description == "café"


def test_find_removed_matches_name_or_normalized_repo(tmp_path):
    (tmp_path / "removed.yaml").write_text(yaml.safe_dump({"removed": [
        {"name": "evil", "repo": "https://github.com/x/evil.git", "reason": "malware", "date": "2026-01-01"}]}))
    assert pc.find_removed("evil", tmp_path).reason == "malware"
    assert pc.find_removed("https://github.com/x/EVIL/", tmp_path) is not None
    assert pc.find_removed("https://github.com/x/fine", tmp_path) is None
    # Scheme/host/user spellings are not identity: every git way of naming the repo is blocked.
    for spelling in ("git@github.com:x/evil.git", "ssh://git@github.com/x/evil", "http://github.com/x/evil",
                     "https://www.github.com/x/evil/", "git://github.com/x/evil.git"):
        assert pc.find_removed(spelling, tmp_path) is not None, spelling
    assert pc.find_removed("git@gitlab.com:x/evil.git", tmp_path) is None  # different host stays distinct


@pytest.mark.parametrize("stale", [False, True])
def test_live_catalog_falls_back_to_in_tree_and_unions_removals(tmp_path, monkeypatch, stale):
    """Offline live pins expire, but a cached removal keeps blocking installs."""
    import httpx

    requests = []
    stream = httpx.stream

    def record_stream(*args, **kwargs):
        requests.append(args)
        return stream(*args, **kwargs)

    monkeypatch.setattr(httpx, "stream", record_stream)
    cache = tmp_path / "cache" / "plugin-catalog.json"
    monkeypatch.setattr(pc, "_live_cache_path", lambda: cache)
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", ("http://127.0.0.1:9/nope",))  # unreachable
    assert [e.name for e in pc.load_catalog_live()] == [e.name for e in pc.load_catalog()]

    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"entries": [_entry("live-only", description="café")],
                                 "removed": [{"name": "pulled-live", "reason": "cve"}]},
                                ensure_ascii=False), encoding="utf-8-sig")
    if stale:
        os.utime(cache, (1, 1))
    requests.clear()
    # The unreachable fetch above armed the failure window; a stale cache must still
    # trigger a real retry once that window has passed.
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)
    entries = pc.load_catalog_live()
    if stale:
        assert [e.name for e in entries] == [e.name for e in pc.load_catalog()]
    else:
        assert [e.name for e in entries] == ["live-only"]
        assert entries[0].description == "café"
    assert bool(requests) is stale
    assert pc.find_removed("pulled-live").reason == "cve"
    cache.write_text("{", encoding="utf-8-sig")
    assert [e.name for e in pc.load_catalog_live()] == [e.name for e in pc.load_catalog()]


def _fresh_cache(tmp_path, monkeypatch, doc: dict):
    cache = tmp_path / "cache" / "plugin-catalog.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(doc))
    monkeypatch.setattr(pc, "_live_cache_path", lambda: cache)
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", ("http://127.0.0.1:9/nope",))  # never reached / unreachable
    return cache


def test_newer_in_tree_pin_outranks_a_fresh_live_cache(tmp_path, monkeypatch):
    """Right after `hermes update` bumps an in-tree pin, a live cache fetched BEFORE the bump must not
    re-install the old sha: for the same entry the newer catalog wins (checkout catalog commit time vs
    the doc's generated_at). Live-only entries survive; an older checkout still defers to the doc."""
    old, new = SHA, "a" * 40
    _fresh_cache(tmp_path, monkeypatch, {"generated_at": "2026-09-22T10:00:00Z",
                                         "entries": [_entry("shared", sha=old), _entry("live-only")], "removed": []})
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    (tmp_path / "shared.yaml").write_text(yaml.safe_dump(_entry("shared", sha=new)))
    bump_time = pc._live_generated_time({"generated_at": "2026-09-22T10:00:00Z"}) + 3600
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: bump_time)
    by_name = {e.name: e for e in pc.load_catalog_live()}
    assert by_name["shared"].sha == new and "live-only" in by_name
    assert pc.get_live_catalog_entry("shared") == by_name["shared"]
    # Control: a checkout whose catalog predates the doc takes the live pin.
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: bump_time - 7200)
    assert {e.name: e.sha for e in pc.load_catalog_live()}["shared"] == old
    assert pc.get_live_catalog_entry("shared").sha == old


def test_identical_refresh_renews_both_cache_windows_without_unsettling_defaults(tmp_path, monkeypatch):
    doc = {"entries": [_entry()]}
    cache = _fresh_cache(tmp_path, monkeypatch, doc)
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: None)
    _serve(monkeypatch, doc)
    now = time.time()
    os.utime(cache, (now - pc.LIVE_CATALOG_TTL_SECONDS + 60,) * 2)
    settled = pc.live_cache_signature()
    assert settled is not None
    assert pc.fetch_live_catalog(force=True) == doc
    with monkeypatch.context() as m:
        m.setattr(pc.time, "time", lambda: now + pc.LIVE_CATALOG_TTL_SECONDS - 60)
        m.setattr(pc, "_download_live_catalog", lambda *_: pytest.fail("unexpected refresh"))
        assert pc.live_cache_signature() == settled
        assert pc.fetch_live_catalog() == doc
        assert pc.load_catalog_cached()[0].name == "good-plugin"
        m.setattr(pc.time, "time", lambda: now + pc.LIVE_CATALOG_MAX_STALE_SECONDS - 60)
        assert pc.live_cache_signature() is None
        assert pc._stale_live_cache(cache) == doc
        m.setattr(pc.time, "time", lambda: now + pc.LIVE_CATALOG_MAX_STALE_SECONDS + 60)
        assert pc._stale_live_cache(cache)["entries"] == []
    os.utime(cache, (1, 1))
    assert pc.live_cache_signature() is None
    assert pc.fetch_live_catalog(force=True) == doc
    assert pc.live_cache_signature() is not None
    changed = {"entries": [_entry("changed")]}
    _serve(monkeypatch, changed)
    assert pc.fetch_live_catalog(force=True) == changed
    assert json.loads(cache.read_text()) == changed


def test_shared_download_respects_later_revalidation_of_unchanged_bytes(tmp_path, monkeypatch):
    doc = {"entries": [_entry()]}
    cache = _fresh_cache(tmp_path, monkeypatch, doc)
    os.utime(cache, (1, 1))
    shared = pc.SharedCatalogDownload()
    older = {"entries": [_entry("superseded")]}
    _serve(monkeypatch, older)
    now = time.time()
    with monkeypatch.context() as m:
        m.setattr(pc.time, "time", lambda: now - 120)
        assert shared.document()[0] == older
    _serve(monkeypatch, doc)
    assert pc.fetch_live_catalog(force=True) == doc
    # After the TTL, a slow profile receiving the old download must keep the newer verification.
    monkeypatch.setattr(pc.time, "time", lambda: now + pc.LIVE_CATALOG_TTL_SECONDS + 60)
    with pc.share_catalog_download(shared):
        assert pc.fetch_live_catalog() == doc
    assert json.loads(cache.read_text()) == doc


def test_live_cache_write_never_truncates_the_previous_copy(tmp_path, monkeypatch):
    """The cache is replaced atomically: a reader racing the writer (or a write that dies half-way)
    sees the whole previous document, never a truncated one."""
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [_entry("previous")], "removed": []})
    previous = cache.read_text()

    import utils.files
    _serve(monkeypatch, {"entries": [_entry("fresh")], "removed": []})

    def _dies(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(utils.files, "atomic_replace", _dies)
    pc.fetch_live_catalog(force=True)  # the failed write is swallowed like any other fetch failure
    assert cache.read_text() == previous
    assert not list(cache.parent.glob("*.tmp*"))  # no leftover temp file either


def _serve_with(monkeypatch, handler):
    """Answer every request at the transport: the real httpx client (redirect handling, streaming)
    runs on top, whichever httpx entry point the fetch uses."""
    import httpx

    def handle(self, request):
        resp = handler(request)
        if resp.is_stream_consumed:  # an in-memory body; the network hands back an unread stream
            resp = httpx.Response(resp.status_code, headers=resp.headers, stream=resp.stream)
        return resp
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(pc, "_live_fetch_failed_until", 0.0)


def _serve(monkeypatch, doc: dict):
    import httpx
    _serve_with(monkeypatch, lambda request: httpx.Response(200, json=doc))


def test_a_catalog_doc_past_two_mib_is_still_accepted(tmp_path, monkeypatch):
    """The published doc crossed 2 MiB on 2026-11-09 (1,268 entries). A 2 MiB cap made every client drop
    the live doc and install its in-tree pin instead, so catalog bumps merged after the client's own copy
    never reached `hermes plugins install <name>`. A doc of today's size and shape must be taken and cached."""
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    entries = [_entry(f"plugin-{i}", description="x" * 1600, version="1.0.0") for i in range(1400)]
    _serve(monkeypatch, {"generated_at": "2026-11-09T10:18:17Z", "entries": entries, "removed": []})
    doc = pc.fetch_live_catalog(force=True)
    assert doc is not None and len(doc["entries"]) == 1400
    assert len(json.dumps(doc).encode()) > 2 * 1024 * 1024
    assert json.loads(cache.read_text())["generated_at"] == "2026-11-09T10:18:17Z"


def test_curated_fields_the_published_doc_lacks_come_from_the_checkout(tmp_path, monkeypatch):
    """The docs build stamps generated_at at build time, so a doc rebuilt from an older catalog is "newer"
    than a checkout that just added `onboarding`. At the same pin, a curated field the doc does not carry
    comes from the checkout; a doc that carries it (even false) decides, and a different pin never merges."""
    live = [_entry("same"), {**_entry("says-no"), "onboarding": False}, _entry("repinned", sha="b" * 40)]
    _fresh_cache(tmp_path, monkeypatch, {"generated_at": "2026-09-22T10:00:00Z", "entries": live, "removed": []})
    tree = [pc.entry_from_mapping({**_entry(n), "onboarding": True, "title": "T"}, n) for n in ("same", "says-no", "repinned")]
    monkeypatch.setattr(pc, "load_catalog", lambda catalog_dir=None: tree)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0.0)  # checkout older than the doc
    by_name = {e.name: e for e in pc.load_catalog_live()}
    assert (by_name["same"].onboarding, by_name["same"].title) == (True, "T")
    assert by_name["says-no"].onboarding is False and by_name["says-no"].title == "T"
    assert by_name["repinned"].onboarding is False and by_name["repinned"].sha == "b" * 40


def test_in_tree_catalog_time_does_not_lazy_fetch_on_treeless_clones(tmp_path, monkeypatch):
    """``in_tree_catalog_time`` dates the checkout with a pathspec'd ``git log``; the pathspec makes git
    open every commit's tree. On a treeless (``tree:0``) partial clone — the layout ``hermes update``
    produces — none of those trees exist locally, so an unrestricted probe lazy-fetches each one against
    the remote: measured 40-80 s per inventory request, past the desktop's 30s RPC limit (#125683).
    The probe must scope ``GIT_NO_LAZY_FETCH`` to itself so missing objects fail fast into the
    worktree-mtime fallback — never into network work — while a full checkout keeps resolving its time.
    This clone is never checked out, so there is no mtime to fall back to either: ``None`` all the way."""
    import shutil
    import subprocess as sp
    if shutil.which("git") is None:
        pytest.skip("git not available")
    src = tmp_path / "src"
    (src / "plugin-catalog").mkdir(parents=True)
    (src / "plugin-catalog" / "a.yaml").write_text("name: a\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    sp.run(["git", "init", "-q"], cwd=src, check=True, env=env)
    sp.run(["git", "add", "-A"], cwd=src, check=True, env=env)
    sp.run(["git", "commit", "-qm", "seed"], cwd=src, check=True, env=env)
    sp.run(["git", "config", "uploadpack.allowFilter", "true"], cwd=src, check=True, env=env)

    def local_object_types(repo):
        out = sp.run(["git", "cat-file", "--batch-all-objects", "--batch-check"], cwd=repo,
                     capture_output=True, text=True, env=env, check=False)
        return {line.split()[1] for line in out.stdout.splitlines() if line}

    dst = tmp_path / "treeless"
    # file:// (not a plain path) so the clone goes through upload-pack and honors the filter.
    sp.run(["git", "clone", "-q", "--filter=tree:0", "--no-checkout", src.as_uri(), str(dst)],
           check=True, env=env)
    if "tree" in local_object_types(dst):  # transport ignored the filter: no missing objects to protect
        pytest.skip("file:// transport did not honor --filter=tree:0")

    monkeypatch.setattr(pc, "get_catalog_dir", lambda: dst / "plugin-catalog")
    monkeypatch.setattr(pc, "_in_tree_catalog_time", -1.0)  # resolve afresh in this test
    assert pc.in_tree_catalog_time() is None
    assert "tree" not in local_object_types(dst)  # the probe lazy-fetched nothing

    monkeypatch.setattr(pc, "get_catalog_dir", lambda: src / "plugin-catalog")
    monkeypatch.setattr(pc, "_in_tree_catalog_time", -1.0)
    assert pc.in_tree_catalog_time() is not None  # a full checkout still resolves its commit time


def test_treeless_checkout_still_outranks_a_doc_fetched_before_the_bump(tmp_path, monkeypatch):
    """On the treeless layout the history probe fails fast, and ``None`` would feed the frozen-copy
    rule that lets the live doc win — re-pinning the old sha on exactly the checkouts ``hermes
    update`` just bumped. The checked-out files' mtime must stand in for the unreadable commit time
    (fresh checkout ⇒ in-tree pin wins; catalog files older than the doc ⇒ live pin wins), with no
    tree lazy-fetch anywhere (#125716 review)."""
    import shutil
    import subprocess as sp
    if shutil.which("git") is None:
        pytest.skip("git not available")
    src = tmp_path / "src"
    (src / "plugin-catalog").mkdir(parents=True)
    (src / "plugin-catalog" / "a.yaml").write_text("name: a\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    sp.run(["git", "init", "-q"], cwd=src, check=True, env=env)
    sp.run(["git", "add", "-A"], cwd=src, check=True, env=env)
    sp.run(["git", "commit", "-qm", "seed"], cwd=src, check=True, env=env)
    (src / "plugin-catalog" / "a.yaml").write_text("name: a2\n")
    sp.run(["git", "add", "-A"], cwd=src, check=True, env=env)
    sp.run(["git", "commit", "-qm", "bump"], cwd=src, check=True, env=env)
    sp.run(["git", "config", "uploadpack.allowFilter", "true"], cwd=src, check=True, env=env)

    def local_object_types(repo):
        out = sp.run(["git", "cat-file", "--batch-all-objects", "--batch-check"], cwd=repo,
                     capture_output=True, text=True, env=env, check=False)
        return {line.split()[1] for line in out.stdout.splitlines() if line}

    dst = tmp_path / "treeless"
    # file:// (not a plain path) so the clone goes through upload-pack and honors the filter.
    sp.run(["git", "clone", "-q", "--filter=tree:0", "--no-checkout", src.as_uri(), str(dst)],
           check=True, env=env)
    if "tree" in local_object_types(dst):  # transport ignored the filter: no missing objects to protect
        pytest.skip("file:// transport did not honor --filter=tree:0")
    # Checking out only fetches HEAD's trees; the seed commit's tree stays missing, so the
    # pathspec'd probe keeps failing — while the worktree files (and their mtimes) land.
    sp.run(["git", "-C", str(dst), "checkout", "-q"], check=True, env=env)
    probe = sp.run(["git", "-C", str(dst), "log", "-1", "--format=%ct", "--", "plugin-catalog"],
                   capture_output=True, env={**env, "GIT_NO_LAZY_FETCH": "1"}, check=False)
    assert probe.returncode != 0  # the probe really is blind on this layout, like a real update

    old, new = SHA, "a" * 40
    _fresh_cache(tmp_path, monkeypatch, {"generated_at": "2026-09-22T10:00:00Z",
                                         "entries": [_entry("shared", sha=old)], "removed": []})
    monkeypatch.setattr(pc, "load_catalog", lambda catalog_dir=None: [pc.entry_from_mapping(_entry("shared", sha=new), "t")])
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: dst / "plugin-catalog")
    monkeypatch.setattr(pc, "_in_tree_catalog_time", -1.0)  # resolve afresh: probe fails, mtime stands in
    assert {e.name: e.sha for e in pc.load_catalog_live()}["shared"] == new

    # Control: catalog files older than the doc mean the checkout is the stale side — live pin wins.
    for p in (dst / "plugin-catalog").rglob("*"):
        os.utime(p, (0, 0))
    monkeypatch.setattr(pc, "_in_tree_catalog_time", -1.0)
    assert {e.name: e.sha for e in pc.load_catalog_live()}["shared"] == old


class _Repo:
    def __init__(self, root: Path, *clone: str) -> None:
        self.root = root
        root.mkdir()
        self.git(*(["clone", "-q", *clone, "."] if clone else ["init", "-q", "-b", "main"]))

    def git(self, *args: str) -> str:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        return sp.run(["git", *args], cwd=self.root, check=True, env=env, capture_output=True, text=True).stdout.strip()

    def commit(self, text: str, name: str = "plugin-catalog/shared.yaml") -> str:
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", text)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path):
    """``(upstream, clone)``: the published repository, and a function that clones it with extra flags."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    upstream = _Repo(tmp_path / "upstream")
    upstream.git("config", "uploadpack.allowFilter", "true")
    return upstream, lambda *flags: _Repo(tmp_path / "checkout", *flags, upstream.root.as_uri())


@pytest.fixture
def pin(tmp_path, monkeypatch):
    """Whose pin wins for *checkout*, "ours" or "theirs", against a feed built from *source_commit*."""
    monkeypatch.setattr(pc, "load_catalog", lambda catalog_dir=None: [
        pc.entry_from_mapping(_entry("shared", sha="a" * 40), "t")])
    monkeypatch.setattr(pc, "_in_tree_catalog_time", -1.0)

    monkeypatch.setattr(pc, "get_catalog_entry", lambda name: next(e for e in pc.load_catalog() if e.name == name))

    def winner(checkout: _Repo, source_commit: str | None, generated_at: str) -> str:
        monkeypatch.setattr(pc, "get_catalog_dir", lambda: checkout.root / "plugin-catalog")
        _fresh_cache(tmp_path, monkeypatch, {"generated_at": generated_at, "source_commit": source_commit,
                                             "entries": [_entry("shared", sha=SHA)], "removed": []})
        merged = {e.name: e for e in pc.load_catalog_live()}["shared"]
        assert pc.get_live_catalog_entry("shared") == merged
        return {SHA: "theirs", "a" * 40: "ours"}[merged.sha]

    return winner


def _site_built_late(upstream, clone):
    feed = upstream.commit("v1")
    upstream.commit("v2")
    return clone(), feed


def _change_taken_back(upstream, clone):
    upstream.commit("v1")
    feed = upstream.commit("v2")
    upstream.commit("v1")
    return clone(), feed


def _pull_request_merged_after_the_build(upstream, clone):
    upstream.commit("v1")
    upstream.git("checkout", "-q", "-b", "pr")
    upstream.commit("v2")
    upstream.git("checkout", "-q", "main")
    feed = upstream.commit("other", "other.txt")
    upstream.git("merge", "-q", "--no-ff", "-m", "merge", "pr")
    return clone("--filter=tree:0"), feed


def _catalog_edited_by_the_user(upstream, clone):
    feed = upstream.commit("v1")
    checkout = clone()
    checkout.commit("mine")
    return checkout, feed


def _older_release_merged_locally(upstream, clone):
    upstream.commit("v1")
    checkout = clone()
    checkout.commit("notes", "notes.txt")
    upstream.commit("v2")
    upstream.git("tag", "release")
    feed = upstream.commit("v3")
    checkout.git("fetch", "-q", "--tags", "origin")
    checkout.git("merge", "-q", "--no-ff", "-m", "merge", "release")
    return checkout, feed


def _unrelated_commit_in_a_treeless_clone(upstream, clone):
    upstream.commit("v1")
    checkout = clone("--filter=tree:0")
    checkout.commit("notes", "notes.txt")
    return checkout, upstream.commit("v2")


@pytest.mark.parametrize(("history", "wins"), [
    (_site_built_late, "ours"), (_change_taken_back, "ours"), (_pull_request_merged_after_the_build, "ours"),
    (_catalog_edited_by_the_user, "ours"),
    (_older_release_merged_locally, "theirs"), (_unrelated_commit_in_a_treeless_clone, "theirs"),
])
def test_a_checkout_keeps_its_pins_exactly_when_it_contains_the_feeds_commit(repos, pin, history, wins):
    """A late site build made an older catalog look newer than a fresh `hermes update`, and local commits
    make an old one look new. Whatever the dates say, only the history tells which side has the other's changes."""
    checkout, feed = history(*repos)
    assert pin(checkout, feed, generated_at="2099-01-01T00:00:00Z" if wins == "ours" else "2000-01-01T00:00:00Z") == wins


def test_a_checkout_updated_while_this_process_runs_counts_at_once(repos, pin):
    """`hermes update` in one terminal, `/plugins update` in a chat that was already open."""
    upstream, clone = repos
    upstream.commit("v1")
    checkout = clone()
    feed = upstream.commit("v2")
    assert pin(checkout, feed, generated_at="2000-01-01T00:00:00Z") == "theirs"
    checkout.git("pull", "-q")
    assert pin(checkout, feed, generated_at="2099-01-01T00:00:00Z") == "ours"


@pytest.mark.parametrize(("flags", "source"), [
    ([], None), ([], "main"), (["--depth=1"], "HEAD~1"), (["--depth=2"], "HEAD~1"),
])
def test_dates_still_decide_when_the_history_cannot_tell(repos, pin, flags, source):
    upstream, clone = repos
    upstream.commit("v1")
    upstream.commit("v2")
    checkout = clone(*flags)
    if flags:
        source = upstream.git("rev-parse", source)
    assert pin(checkout, source, generated_at="2000-01-01T00:00:00Z") == "ours"
    assert pin(checkout, source, generated_at="2099-01-01T00:00:00Z") == "theirs"


def _redirecting_to(target: str, doc: dict):
    import httpx

    def handler(request):
        if request.url.host == "hermes-agent.nousresearch.com":
            return httpx.Response(301, headers={"location": target})
        return httpx.Response(200, json=doc)
    return handler


@pytest.mark.parametrize("target", ["https://evil.example/plugin-catalog.json",
                                    "http://nousresearch.github.io/hermes-agent/docs/api/plugin-catalog.json"])
def test_a_redirect_off_the_catalog_hosts_is_a_failed_fetch(tmp_path, monkeypatch, target):
    """The doc names the repo + sha every catalog install clones: a redirect onto another host (or a
    downgrade to http) must not let whoever answers there pick them (#127900)."""
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", ("https://hermes-agent.nousresearch.com/docs/api/plugin-catalog.json",))
    _serve_with(monkeypatch, _redirecting_to(target, {"entries": [_entry("hijacked")], "removed": []}))
    assert pc.fetch_live_catalog(force=True) is None
    assert not cache.exists()
    assert "hijacked" not in {e.name for e in pc.load_catalog_live()}


def test_the_docs_host_redirect_to_github_pages_is_followed(tmp_path, monkeypatch):
    """The published doc really lives behind a 301 to GitHub Pages; that hop must keep working."""
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", ("https://hermes-agent.nousresearch.com/docs/api/plugin-catalog.json",))
    pages = "https://nousresearch.github.io/hermes-agent/docs/api/plugin-catalog.json"
    _serve_with(monkeypatch, _redirecting_to(pages, {"entries": [_entry("published")], "removed": []}))
    assert [e["name"] for e in pc.fetch_live_catalog(force=True)["entries"]] == ["published"]


def test_the_cdn_mirror_is_read_first_and_the_docs_url_when_it_is_down(tmp_path, monkeypatch):
    """Shipped URL order: hermes-assets first; a failing mirror falls back to the docs host's redirect."""
    import httpx
    shipped = pc.LIVE_CATALOG_URLS
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", shipped)
    asked, cdn_up = [], [True]
    pages = "https://nousresearch.github.io/hermes-agent/docs/api/plugin-catalog.json"
    docs = _redirecting_to(pages, {"entries": [_entry("from-docs")], "removed": []})

    def handler(request):
        asked.append(request.url.host)
        if request.url.host == "hermes-assets.nousresearch.com":
            return (httpx.Response(200, json={"entries": [_entry("from-cdn")], "removed": []})
                    if cdn_up[0] else httpx.Response(503))
        return docs(request)

    _serve_with(monkeypatch, handler)
    assert [e["name"] for e in pc.fetch_live_catalog(force=True)["entries"]] == ["from-cdn"]
    assert asked == ["hermes-assets.nousresearch.com"]
    asked.clear()
    cdn_up[0] = False
    assert [e["name"] for e in pc.fetch_live_catalog(force=True)["entries"]] == ["from-docs"]
    assert asked == ["hermes-assets.nousresearch.com", "hermes-agent.nousresearch.com", "nousresearch.github.io"]


@pytest.mark.parametrize("mirror_body", [b"{not json", b'{"items": []}'])
def test_a_mirror_answering_200_with_a_broken_document_falls_back_to_the_docs_url(
        tmp_path, monkeypatch, mirror_body):
    """A 200 is not a catalog: an unusable document on the mirror must not hide the docs host's one."""
    import httpx
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "LIVE_CATALOG_URLS", (
        "https://hermes-assets.nousresearch.com/api/plugin-catalog.json",
        "https://hermes-agent.nousresearch.com/docs/api/plugin-catalog.json"))
    pages = "https://nousresearch.github.io/hermes-agent/docs/api/plugin-catalog.json"
    docs = _redirecting_to(pages, {"entries": [_entry("from-docs")], "removed": []})

    def handler(request):
        if request.url.host == "hermes-assets.nousresearch.com":
            return httpx.Response(200, content=mirror_body, headers={"content-type": "application/json"})
        return docs(request)

    _serve_with(monkeypatch, handler)
    assert [e["name"] for e in pc.fetch_live_catalog(force=True)["entries"]] == ["from-docs"]


def test_an_endless_body_stops_at_the_cap(tmp_path, monkeypatch):
    """The cap bounds what is read off the wire, not what is checked after buffering a whole body."""
    import httpx
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "_MAX_LIVE_BYTES", 64 * 1024)
    sent = []

    def endless():
        while len(sent) < 10_000:  # 10 MB backstop so a buffering reader fails instead of hanging
            sent.append(1)
            yield b" " * 1024

    _serve_with(monkeypatch, lambda request: httpx.Response(200, content=endless()))
    assert pc.fetch_live_catalog(force=True) is None
    assert len(sent) <= 128


def test_a_gzip_bomb_is_refused_without_inflating_it(tmp_path, monkeypatch):
    """httpx inflates each compressed wire chunk whole (and chains ``gzip, gzip``) before a caller
    sees it, so the cap must be applied while inflating: 64 MiB of spaces in one ~64 KB chunk is
    refused with peak memory near the cap, not near the decoded size."""
    import gzip
    import httpx
    import tracemalloc
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "_MAX_LIVE_BYTES", 1024 * 1024)
    bomb = gzip.compress(b" " * (64 * 1024 * 1024))

    class _Wire(httpx.SyncByteStream):  # an unread body, as the network hands it over
        def __init__(self, raw: bytes):
            self.raw = raw

        def __iter__(self):
            yield self.raw

    for encoding in ("gzip", "gzip, gzip"):
        payload = gzip.compress(bomb) if encoding == "gzip, gzip" else bomb
        # ``content=`` would make httpx inflate the bomb while building the stub; the wire is a stream
        _serve_with(monkeypatch, lambda request, p=payload, e=encoding: httpx.Response(
            200, headers={"content-encoding": e}, stream=_Wire(p)))
        tracemalloc.start()
        try:
            assert pc.fetch_live_catalog(force=True) is None
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 16 * 1024 * 1024, (encoding, peak)
        assert not cache.exists()


def test_a_gzipped_catalog_doc_is_still_read(tmp_path, monkeypatch):
    """GitHub Pages serves the doc gzipped; inflating it ourselves must keep that path working."""
    import gzip
    import httpx
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    doc = json.dumps({"entries": [_entry("published")], "removed": []}).encode()
    _serve_with(monkeypatch, lambda request: httpx.Response(
        200, headers={"content-encoding": "gzip"}, content=gzip.compress(doc)))
    assert [e["name"] for e in pc.fetch_live_catalog(force=True)["entries"]] == ["published"]


@pytest.mark.parametrize("tail", [b"", b"trailing junk after the member"], ids=["never-ends", "trailing-junk"])
def test_an_endless_gzip_stream_that_inflates_to_nothing_stops_at_the_cap(tmp_path, monkeypatch, tail):
    """The decoded-size check can't see a gzip stream whose blocks inflate to nothing (or junk after
    its last member), so the raw byte count is what stops it."""
    import gzip
    import httpx
    import zlib
    cache = _fresh_cache(tmp_path, monkeypatch, {"entries": [], "removed": []})
    cache.unlink()
    monkeypatch.setattr(pc, "_MAX_LIVE_BYTES", 64 * 1024)
    sent = []

    class _Wire(httpx.SyncByteStream):
        def __iter__(self):
            if tail:
                yield gzip.compress(b"{}") + tail
            else:
                head = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
                yield head.compress(b"") + head.flush(zlib.Z_FULL_FLUSH)
            while len(sent) < 10_000:  # 10 MB backstop so an unbounded reader fails instead of hanging
                sent.append(1)
                yield (tail or b"\x00\x00\x00\xff\xff") * 200  # empty stored blocks, never final

    _serve_with(monkeypatch, lambda request: httpx.Response(
        200, headers={"content-encoding": "gzip"}, stream=_Wire()))
    assert pc.fetch_live_catalog(force=True) is None
    assert len(sent) <= 128


def test_load_catalog_cached_merges_like_live_without_network(tmp_path, monkeypatch):
    """load_catalog_cached reuses entries_from_live_payload without HTTP and returns None past TTL."""
    in_tree_dir = tmp_path / "catalog"
    in_tree_dir.mkdir()
    newer_sha = "b" * 40
    (in_tree_dir / "demo.yaml").write_text(yaml.safe_dump(_entry("demo", sha=newer_sha, tier="official", default=True)))
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: in_tree_dir)
    monkeypatch.setattr(pc, "_in_tree_catalog_time", 2_000_000_000.0)
    monkeypatch.setattr(pc, "_download_live_catalog", lambda *_a, **_k: pytest.fail("cached read must not hit network"))

    cache = _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2025-01-01T00:00:00+00:00",
        "entries": [_entry("demo", sha=SHA, tier="official")],
        "removed": [],
    })
    cached = pc.load_catalog_cached()
    assert cached is not None and len(cached) == 1
    assert cached[0].sha == newer_sha and cached[0].default is True
    assert pc.live_cache_signature() is not None

    expired = time.time() - pc.LIVE_CATALOG_TTL_SECONDS - 60
    os.utime(cache, (expired, expired))
    assert pc.load_catalog_cached() is None
    assert pc.live_cache_signature() is None


@pytest.mark.parametrize("command", ["search", "info"])
def test_text_catalog_uses_current_live_pins_without_reading_tree(command, tmp_path, monkeypatch, capsys):
    """The text views never display the extra curated fields. JSON still needs them."""
    from hermes_cli import plugins_cmd_catalog as commands

    _fresh_cache(tmp_path, monkeypatch, {"generated_at": "2026-09-22T10:00:00Z", "entries": [_entry()]})
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0.0)
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    (tmp_path / "renamed.yaml").write_text(yaml.safe_dump(_entry(title="From checkout")))
    with monkeypatch.context() as m:
        m.setattr(pc, "load_catalog", lambda: pytest.fail("read an older catalog for text output"))
        {"search": commands.cmd_search, "info": commands.cmd_info}[command]("good-plugin")
        assert "good-plugin" in capsys.readouterr().out
    commands.cmd_search("good-plugin", json_output=True)
    assert json.loads(capsys.readouterr().out)["results"][0]["title"] == "From checkout"


def test_full_loads_resolve_version_defaults_before_merging_and_returning(tmp_path, monkeypatch):
    from hermes_cli import plugins_manifest, version_info

    tree = tmp_path / "tree"
    tree.mkdir()
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tree)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0)
    events = []
    monkeypatch.setattr(version_info, "prefetch_version_info", lambda: events.append("prefetch"))
    running = "2.0.0"

    def version():
        events.append("resolve")
        return running

    monkeypatch.setattr(plugins_manifest, "running_hermes_version", version)
    shipped = _entry("shipped", tier="official", default=">=2")
    assert pc.entry_from_mapping(shipped, "single").default is True
    assert events == ["resolve"]
    events.clear()
    (tree / "shipped.yaml").write_text(yaml.safe_dump(shipped))
    _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2026-09-22T10:00:00Z",
        "entries": [_entry("shipped", tier="official"), _entry("live", tier="verified", default=">=2")],
    })

    assert [e.default for e in pc.load_catalog_live()] == [True, True]
    assert events[0] == "prefetch"
    assert [e.default for e in pc.load_catalog_live(include_curated=False)] == [False, True]
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 2_000_000_000)
    older = {"generated_at": "2026-09-22T10:00:00Z", "entries": [_entry("shipped", sha="a" * 40)]}
    [winner] = pc.entries_from_live_payload(older)
    assert winner.sha == SHA and winner.default
    running = "1.0.0"
    assert [e.default for e in pc.load_catalog_live()] == [False, False]


def test_offline_defaults_only_prefetch_for_eligible_version_gates(tmp_path, monkeypatch, caplog):
    from hermes_cli import plugins_manifest, version_info

    starts = []
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "fetch_live_catalog", lambda: None)
    monkeypatch.setattr(version_info, "prefetch_version_info", lambda: starts.append(True))
    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: "2.0")
    (tmp_path / "community.yaml").write_text(yaml.safe_dump(_entry("community", default=">=2")))
    [community] = pc.load_catalog_live()
    assert not community.default and "ignoring default" in caplog.text and not starts
    for name in ("one", "two"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(_entry(name, tier="official", default=">=2")))
    entries = pc.load_catalog_live()
    assert all(e.shipped_fallback for e in entries)
    assert [e.name for e in entries if e.default] == ["one", "two"]
    assert len(starts) == 1


def test_get_catalog_entry_skips_unrelated_yaml_files(tmp_path, monkeypatch):
    """Single-entry lookup parses only <name>.yaml on a direct hit, skips non-matching files on a
    miss, and still finds entries whose filename differs from their declared name or uses escapes."""
    (tmp_path / "direct.yaml").write_text(
        f"name: direct\nrepo: https://github.com/o/direct\nsha: {SHA}\ndescription: d\nmaintainer: m\n",
        encoding="utf-8",
    )
    (tmp_path / "hermes-alias.yaml").write_text(
        f"name: real-alias\nrepo: https://github.com/o/alias\nsha: {SHA}\ndescription: d\nmaintainer: m\n",
        encoding="utf-8",
    )
    (tmp_path / "escaped.yaml").write_text(
        f'name: "\\u0065sc-name"\nrepo: https://github.com/o/esc\nsha: {SHA}\ndescription: d\nmaintainer: m\n',
        encoding="utf-8",
    )
    for i in range(5):
        (tmp_path / f"unrelated-{i}.yaml").write_text(
            f"name: unrelated-{i}\nrepo: https://github.com/o/u{i}\nsha: {SHA}\ndescription: d\nmaintainer: m\n",
            encoding="utf-8",
        )

    parsed: list[str] = []
    real_read_yaml = pc._read_yaml

    def _counting_read_yaml(path):
        parsed.append(path.name)
        return real_read_yaml(path)

    monkeypatch.setattr(pc, "_read_yaml", _counting_read_yaml)

    hit = pc.get_catalog_entry("direct", catalog_dir=tmp_path)
    assert hit is not None and hit.name == "direct"
    assert parsed == ["direct.yaml"]

    parsed.clear()
    alias = pc.get_catalog_entry("real-alias", catalog_dir=tmp_path)
    assert alias is not None and alias.name == "real-alias"
    assert "hermes-alias.yaml" in parsed
    assert not any(name.startswith("unrelated-") for name in parsed)

    parsed.clear()
    escaped = pc.get_catalog_entry("esc-name", catalog_dir=tmp_path)
    assert escaped is not None and escaped.name == "esc-name"
    assert parsed == ["escaped.yaml"]

    (tmp_path / "split.yaml").write_text(
        f'name: "split-\\\n  name"\nrepo: https://github.com/o/split\nsha: {SHA}\n', encoding="utf-8")
    (tmp_path / "unrelated-quote.yaml").write_text(
        f'name: quote\ndescription: "a \\"quote\\""\nrepo: https://github.com/o/q\nsha: {SHA}\n', encoding="utf-8")
    assert pc.get_catalog_entry("split-name", tmp_path).name == "split-name"

    parsed.clear()
    assert pc.get_catalog_entry("no-such-plugin", catalog_dir=tmp_path) is None
    assert not any(name.startswith("unrelated-") for name in parsed)


def test_named_lookup_reads_only_its_manifest_and_supports_renamed_files(tmp_path, monkeypatch):
    for name in ("alpha", "beta"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(_entry(name)), encoding="utf-8")
    reads = []
    read = pc._read_yaml
    monkeypatch.setattr(pc, "_read_yaml", lambda path: reads.append(path.name) or read(path))
    entry = pc.get_catalog_entry("beta", tmp_path)
    assert reads == ["beta.yaml"]
    entry.capabilities.provides_tools.clear()
    (tmp_path / "alpha.yaml").rename(tmp_path / "custom.yaml")
    assert pc.get_catalog_entry("alpha", tmp_path).name == "alpha"
    assert pc.get_catalog_entry("beta", tmp_path).capabilities.provides_tools == ["t1"]
    # Missing names hit the memoised name index without re-parsing YAML files.
    reads.clear()
    assert pc.get_catalog_entry("nonexistent", tmp_path) is None
    assert reads == []


def test_live_merge_skips_yaml_parse_for_unchanged_manifests_and_keeps_renamed_and_curated(tmp_path, monkeypatch):
    """``entries_from_live_payload`` avoids YAML-parsing unchanged manifests while still honoring
    newer in-tree SHAs, missing curated fields, and manifests whose filename differs from ``name``."""
    in_tree_dir = tmp_path / "catalog"
    in_tree_dir.mkdir()
    newer_sha = "b" * 40
    # Quoted keys require full parsing, but only for that manifest.
    (in_tree_dir / "quoted.yaml").write_text(yaml.safe_dump(_entry("quoted")).replace("name:", '"name":'), encoding="utf-8")
    # Unchanged entry: matching SHA and all curated fields present in live doc -> zero YAML parse.
    (in_tree_dir / "same.yaml").write_text(
        yaml.safe_dump({**_entry("same"), "onboarding": False, "title": "Same", "default": False}),
        encoding="utf-8",
    )
    # Renamed file with newer SHA -> must be parsed and preferred over live.
    (in_tree_dir / "hermes-renamed.yaml").write_text(
        yaml.safe_dump({**_entry("renamed", sha=newer_sha), "onboarding": False, "title": "Renamed", "default": False}),
        encoding="utf-8",
    )
    # Matching SHA but live doc omits curated fields -> must be parsed to backfill curated fields.
    (in_tree_dir / "curated.yaml").write_text(
        yaml.safe_dump({**_entry("curated"), "onboarding": True, "title": "Curated Title", "default": True}),
        encoding="utf-8",
    )
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: in_tree_dir)
    monkeypatch.setattr(pc, "_in_tree_catalog_time", 2_000_000_000.0)
    parsed_files: list[str] = []
    real_read = pc._read_yaml
    monkeypatch.setattr(pc, "_read_yaml", lambda path: parsed_files.append(path.name) or real_read(path))

    payload = {
        "generated_at": "2025-01-01T00:00:00+00:00",
        "entries": [
            {**_entry("same"), "onboarding": False, "title": "Same", "default": False},
            {**_entry("renamed", sha=SHA), "onboarding": False, "title": "Old", "default": False},
            _entry("curated"),  # lacks curated fields
            _entry("live-only"),
        ],
        "removed": [],
    }
    merged = {e.name: e for e in pc.entries_from_live_payload(payload)}
    assert merged["same"].sha == SHA
    assert merged["renamed"].sha == newer_sha
    assert merged["curated"].onboarding is True and merged["curated"].title == "Curated Title"
    assert "live-only" in merged
    assert "same.yaml" not in parsed_files
    assert set(parsed_files) == {"hermes-renamed.yaml", "curated.yaml", "quoted.yaml"}


def test_live_pin_lookup_only_parses_the_requested_plugin(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    for name in ("alpha", "beta"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(_entry(name, title="Local title")))
    _fresh_cache(tmp_path, monkeypatch, {"entries": [_entry("alpha"), _entry("beta")]})
    parsed = []
    parse = pc.entry_from_mapping
    monkeypatch.setattr(pc, "entry_from_mapping", lambda row, label: parsed.append(row["name"]) or parse(row, label))
    assert pc.get_live_catalog_entry("beta").title == "Local title"
    assert set(parsed) == {"beta"}


def test_exact_lookup_agrees_with_catalog_on_pin_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: None)
    (tmp_path / "custom.yaml").write_text(yaml.safe_dump(_entry("target", version="2")))
    for entries in ([_entry("target", sha="a" * 40, version="1")],
                    [_entry("target", sha="a" * 40, version="3")],
                    [_entry("other"), _entry("target", sha="broken")], [_entry("broken", sha="bad")], []):
        _fresh_cache(tmp_path, monkeypatch, {"entries": entries})
        expected = next((e for e in pc.load_catalog_live() if e.name == "target"), None)
        actual = pc.get_live_catalog_entry("target")
        assert actual == expected
        assert pc.find_catalog_entry_for_user("target") == expected
        if expected is not None:
            assert actual.shipped_fallback == expected.shipped_fallback
    monkeypatch.setattr(pc, "fetch_live_catalog", lambda: None)
    assert pc.get_live_catalog_entry("target").shipped_fallback


def test_exact_lookup_uses_first_valid_pin_and_last_rows_explicit_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: None)
    (tmp_path / "target.yaml").write_text(yaml.safe_dump(_entry("target", title="Local", onboarding=True)))
    _fresh_cache(tmp_path, monkeypatch, {"entries": [
        _entry("target", sha="bad"), _entry("target"),
        _entry("target", sha="b" * 40, title="", onboarding=False),
    ]})
    entry = pc.get_live_catalog_entry("target")
    assert entry == pc.load_catalog_live()[0]
    assert (entry.sha, entry.title, entry.onboarding) == (SHA, "", False)


@pytest.mark.parametrize(("text", "header"), [
    ("name: 'plug'  # note\r\nrepo: https://x\r\nsha: " + SHA + "\r\n", ("plug", SHA)),  # a Windows checkout
    ("\ufeffrepo: https://x\n  name: nested\nsha: " + SHA.upper() + "\nname: plug", ("plug", SHA)),
    ("name: one\nsha: " + SHA + "\nname: two\n", None),  # YAML decides which of two counts
    ("name: &anchor plug\nsha: " + SHA + "\n", None),
    ("name: plug\nsha: " + SHA + "\n---\nname: other\n", None),
])
def test_a_manifest_header_is_read_without_yaml_only_when_it_is_plain(tmp_path, text, header):
    manifest = tmp_path / "plug.yaml"
    manifest.write_bytes(text.encode("utf-8"))
    assert pc._read_manifest_header(manifest) == header


@pytest.mark.parametrize("tree_time", [0.0, None, 2_000_000_000.0])
def test_search_matches_filtering_the_resolved_catalog(tmp_path, monkeypatch, tree_time):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: tree_time)
    (tmp_path / "local.yaml").write_text(yaml.safe_dump(_entry("local", sha="b" * 40, version="2",
                                                              description="Tree description")))
    (tmp_path / "alias.yaml").write_text(yaml.safe_dump(_entry("shared", title="Checkout", onboarding=True)))
    _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2026-09-22T10:00:00Z",
        "entries": [_entry("local", version="1", description="Live description"),
                    _entry("shared", onboarding=False, capabilities={"provides_tools": ["find_me"]})],
    })
    full = pc.load_catalog_live()
    for query in ("TREE", "live", "Shared", "find_me", "missing", " ", ""):
        assert pc.load_catalog_live(query=query) == pc.filter_entries(full, query)


@pytest.mark.parametrize("tree_time", [0.0, None, 2_000_000_000.0])
def test_a_category_is_what_filtering_the_resolved_catalog_leaves(tmp_path, monkeypatch, caplog, tree_time):
    """Whichever source is newer: a checkout that wins a pin decides that entry's category too."""
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: tree_time)
    for file, entry in (
            ("becomes.yaml", _entry("becomes", sha="b" * 40, version="2", category="platform")),
            ("leaves.yaml", _entry("leaves", sha="b" * 40, version="2", category="tools")),
            ("alias.yaml", _entry("renamed", title="Checkout", onboarding=True, category="platform"))):
        (tmp_path / file).write_text(yaml.safe_dump(entry))
    _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2026-09-22T10:00:00Z",
        "entries": [_entry("becomes", version="1", category="tools"), _entry("leaves", version="1", category="platform"),
                    _entry("renamed", category="platform"), _entry("published", category="platform"), _entry("plain"),
                    _entry("badpin", sha="bad", category="platform")],
    })
    full = pc.load_catalog_live()
    for category in ("tools", "desktop", "voice", "platform"):
        caplog.clear()
        assert pc.load_catalog_live(category=category) == [e for e in full if e.category == category]
    assert "sha must be a full 40-character hex commit SHA (got 'bad')" in caplog.text
    assert pc.load_catalog_cached(category="platform") == [e for e in full if e.category == "platform"]


def test_offline_lookup_and_narrow_live_search_skip_unrelated_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0)
    for name in ("target", "other"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(_entry(name, title="From checkout")))
    parsed = []
    read = pc._read_yaml
    monkeypatch.setattr(pc, "_read_yaml", lambda path: parsed.append(path.name) or read(path))
    monkeypatch.setattr(pc, "fetch_live_catalog", lambda: None)
    assert pc.get_live_catalog_entry("target").shipped_fallback
    monkeypatch.setattr(pc, "fetch_live_catalog", lambda: {
        "generated_at": "2026-09-22T10:00:00Z", "entries": [_entry("target"), _entry("other")],
    })
    assert pc.load_catalog_live(query="target")[0].title == "From checkout"
    assert pc.load_catalog_live(query="missing") == []
    assert set(parsed) == {"target.yaml"}


def test_narrow_search_shares_renamed_file_scan_and_keeps_live_only_hits(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0)
    for name in ("hit-a", "hit-b", "other"):
        (tmp_path / f"alias-{name}.yaml").write_text(yaml.safe_dump(_entry(name, title=name)))
    _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2026-09-22T10:00:00Z",
        "entries": [_entry("hit-a"), _entry("hit-live"), _entry("hit-b"), _entry("other")],
    })
    scans = []
    scan = os.scandir
    monkeypatch.setattr(os, "scandir", lambda path: scans.append(path) or scan(path))
    assert [e.title for e in pc.load_catalog_live(query="hit")] == ["hit-a", "", "hit-b"]
    assert scans.count(tmp_path) == 1


def test_cached_removals_follow_profile_and_file_changes_without_sharing_mutable_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    (tmp_path / "removed.yaml").write_text("removed:\n- name: shipped\n")
    first = _fresh_cache(tmp_path / "a", monkeypatch, {"removed": [{"name": "one"}]})
    os.utime(first, (1, 1))
    second = _fresh_cache(tmp_path / "b", monkeypatch, {"removed": [{"name": "two"}]})
    reads = []
    loads = json.loads
    monkeypatch.setattr(pc.json, "loads", lambda data: reads.append(data) or loads(data))
    pc.cached_removed_entries()[-1].name = "changed"
    assert [e.name for e in pc.cached_removed_entries()] == ["shipped", "two"]
    assert len(reads) == 1
    first.replace(second)
    assert [e.name for e in pc.cached_removed_entries()] == ["shipped", "one"]
    monkeypatch.setattr(pc, "_live_cache_path", lambda: first)
    assert [e.name for e in pc.cached_removed_entries()] == ["shipped"]
    second.unlink()
    monkeypatch.setattr(pc, "_live_cache_path", lambda: second)
    assert [e.name for e in pc.cached_removed_entries()] == ["shipped"]


def test_published_removals_are_read_without_parsing_the_catalog(tmp_path, monkeypatch):
    """Each process that loads an installed plugin asks for the recalls; the 7 MB document around them stays unread."""
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    _fresh_cache(tmp_path, monkeypatch, {
        "generated_at": "2026-12-24T00:00:00Z", "entries": [{"name": "x" * 1_000_000}],
        "removed": [{"name": "recalled", "reason": 'says "removed": [] \u00e9'}]})
    monkeypatch.setattr(pc.json, "loads", lambda data: pytest.fail("parsed the whole catalog"))
    assert [(e.name, e.reason) for e in pc.cached_removed_entries()] == [("recalled", 'says "removed": [] \u00e9')]


@pytest.mark.parametrize(("document", "names"), [
    ('{"entries": [], "removed": [{"name": "one"}], "note": "x"}', ["one"]),
    ('{"entries": [{"name": "x", "removed": [{"name": "nested"}]}]}', []),
    ('{"removed": [{"name": "one"}], "note": {"name": "x", "removed": [{"name": "nested"}]}}', ["one"]),
    ('{"entries": [], "removed": [{"name": "one"}]', []),
    ('{"entries": [], "removed": null}', []),
], ids=["not-last", "nested-only", "nested-last", "truncated", "null"])
def test_removals_come_only_from_the_top_level_of_any_layout(tmp_path, monkeypatch, document, names):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    _fresh_cache(tmp_path, monkeypatch, {}).write_text(" " * 300_000 + document, encoding="utf-8")
    assert [e.name for e in pc.cached_removed_entries()] == names


def test_narrow_search_distinguishes_a_live_miss_from_an_unusable_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)
    monkeypatch.setattr(pc, "in_tree_catalog_time", lambda: 0)
    (tmp_path / "target.yaml").write_text(yaml.safe_dump(_entry("target")))
    rows = [_entry("target", sha="broken")]
    monkeypatch.setattr(pc, "fetch_live_catalog", lambda: {
        "generated_at": "2026-09-22T10:00:00Z", "entries": rows,
    })
    assert pc.load_catalog_live(query="target")[0].shipped_fallback
    rows.append(_entry("other"))
    assert pc.load_catalog_live(query="target") == []


def test_info_uses_one_cached_snapshot_for_entry_and_removal_notice(tmp_path, monkeypatch, capsys):
    from hermes_cli import plugins_cmd_catalog as commands

    reads = []
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path)

    def fetch(*, force=False):
        reads.append(force)
        return {"entries": [_entry()], "removed": [{"name": "good-plugin", "reason": "recalled"}]}

    monkeypatch.setattr(pc, "fetch_live_catalog", fetch)
    commands.cmd_info("good-plugin")
    assert "recalled" in capsys.readouterr().out
    assert reads == [False]
    with pc.refresh_catalog_once():
        pc.live_removed_list()
    assert reads == [False, True]
