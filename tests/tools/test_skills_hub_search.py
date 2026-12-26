"""Public catalog reuse across the profiles of one Hermes installation."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest

from agent.runtime_scope import bind_profile_scope
from tests.lock_contention import watch_file_lock_contention
from tests.waiting import wait_until
from tools import skills_hub as hub, skills_hub_http, skills_hub_search
from tools.skills_hub_github import GitHubAuth
from tools.skills_hub_official import HermesIndexSource
from tools.skills_hub_search import HERMES_INDEX_URLS, _load_hermes_index, parallel_search_sources


def _seed_legacy_catalog(root, name):
    home = root / "profiles" / name
    cache = home / "skills" / ".hub" / "index-cache"
    cache.mkdir(parents=True)
    (home / "config.yaml").write_text("{}")
    legacy = cache / "hermes-index.json"
    legacy.write_text('{"skills": [{"name": "legacy"}]}')
    os.utime(legacy, (1, 1))
    return legacy


def test_refresh_prunes_only_legacy_public_catalogs_under_this_root(tmp_path, monkeypatch):
    root = tmp_path / "custom"
    active = _seed_legacy_catalog(root, "active")
    idle = _seed_legacy_catalog(root, "idle")
    retired = _seed_legacy_catalog(root, "retired")
    tombstones = root / "profiles" / ".deleted"
    tombstones.mkdir()
    (tombstones / "retired").touch()
    other = _seed_legacy_catalog(tmp_path / "other", "idle")
    private = idle.with_name("tap.json")
    private.write_text('["private"]')
    catalog = {"skills": [{"name": "public"}]}
    fetch = Mock(return_value=httpx.Response(200, json=catalog))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)

    with bind_profile_scope(root / "profiles" / "active"):
        assert _load_hermes_index() == catalog
    assert not active.exists()
    assert not idle.exists()
    assert retired.is_file()
    assert other.is_file()
    assert private.read_text() == '["private"]'

    # A profile imported after the refresh can retire its copy on a cache hit.
    imported = _seed_legacy_catalog(root, "imported")
    with bind_profile_scope(root / "profiles" / "imported"):
        assert _load_hermes_index() == catalog
    assert not imported.exists()
    fetch.assert_called_once()


def test_shared_revalidation_renews_all_profiles_without_rewriting_catalog(tmp_path, monkeypatch):
    first = _seed_legacy_catalog(tmp_path, "first")
    second = _seed_legacy_catalog(tmp_path, "second")
    catalog = {"skills": [{"name": "public"}]}
    fetch = Mock(side_effect=[httpx.Response(200, json=catalog, headers={"ETag": 'W/"1"'}), httpx.Response(304)])
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(tmp_path / "profiles" / "first"):
        assert _load_hermes_index() == catalog
        shared = skills_hub_search._hermes_index_cache_file()
    assert not first.exists() and not second.exists()
    before = shared.stat().st_mtime_ns
    now = time.time() + skills_hub_search.HERMES_INDEX_TTL + 1
    monkeypatch.setattr(time, "time", lambda: now)
    legacy = _seed_legacy_catalog(tmp_path, "imported")
    with bind_profile_scope(tmp_path / "profiles" / "second"):
        assert _load_hermes_index() == catalog
    assert not legacy.exists()
    with bind_profile_scope(tmp_path / "profiles" / "first"):
        assert _load_hermes_index() == catalog
    assert fetch.call_count == 2
    assert fetch.call_args.kwargs["headers"]["If-None-Match"] == 'W/"1"'
    assert shared.stat().st_mtime_ns == before


def test_failed_cache_write_preserves_offline_copy(tmp_path, monkeypatch):
    legacy = _seed_legacy_catalog(tmp_path, "work")
    catalog = {"skills": [{"name": "fresh"}]}
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", Mock(return_value=httpx.Response(200, json=catalog)))
    monkeypatch.setattr("tools.skills_hub_search.atomic_write_bytes", Mock(side_effect=OSError("disk full")))
    with bind_profile_scope(tmp_path / "profiles" / "work"):
        assert _load_hermes_index() == catalog
    assert legacy.is_file()


def test_read_only_shared_confirmation_is_reused_locally(tmp_path, monkeypatch):
    profile = tmp_path / "profiles" / "work"
    profile.mkdir(parents=True)
    catalog = {"skills": [{"name": "public"}]}
    fetch = Mock(return_value=httpx.Response(200, json=catalog, headers={"ETag": '"v1"'}))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(profile):
        assert _load_hermes_index() == catalog
        shared = skills_hub_search._hermes_index_cache_file()
        local = profile / shared.relative_to(tmp_path)
        original = skills_hub_search.atomic_json_write

        def write_local_only(path, *args, **kwargs):
            if path.parent == shared.parent:
                raise PermissionError("read-only shared cache")
            original(path, *args, **kwargs)

        monkeypatch.setattr(skills_hub_search, "atomic_json_write", write_local_only)
        fetch.return_value = httpx.Response(304)
        now = time.time() + skills_hub_search.HERMES_INDEX_TTL + 1
        monkeypatch.setattr(time, "time", lambda: now)
        assert _load_hermes_index() == catalog
        assert _load_hermes_index() == catalog
    assert fetch.call_count == 2
    assert fetch.call_args.kwargs["headers"]["If-None-Match"] == '"v1"'
    confirmation = json.loads(local.with_suffix(".confirmed.json").read_bytes())
    assert confirmation["sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    assert confirmation["etag"] == '"v1"'


@pytest.mark.parametrize("stale_shared", [False, True])
def test_unwritable_shared_cache_reuses_local_download(tmp_path, monkeypatch, stale_shared):
    profile = tmp_path / "profiles" / "work"
    profile.mkdir(parents=True)
    shared = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
    if stale_shared:
        shared.parent.mkdir(parents=True)
        shared.write_text('{"skills": [{"name": "stale"}]}')
        os.utime(shared, (1, 1))
        # The lock is available but publishing the shared file fails.
        write = skills_hub_search.atomic_write_bytes

        def write_local_only(path, *args, **kwargs):
            if path == shared:
                raise PermissionError("read-only shared catalog")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(skills_hub_search, "atomic_write_bytes", write_local_only)
    else:
        # A real filesystem error on lock creation and publication, even as root.
        (tmp_path / "skills").touch()

    catalog = {"skills": [{"name": "local"}]}
    fetch = Mock(return_value=httpx.Response(200, json=catalog))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(profile):
        assert _load_hermes_index() == catalog
        assert _load_hermes_index() == catalog
    fetch.assert_called_once()
    local = profile / shared.relative_to(tmp_path)
    assert json.loads(local.read_text()) == catalog


def test_mixed_catalog_keeps_usable_entries_and_corrects_count(tmp_path, monkeypatch):
    row = {"name": "browse", "identifier": "browse-sh/site", "source": "browse-sh",
           "tags": ["web"], "extra": {"hostname": "example.org"}}
    response = {"version": 1, "skill_count": 2, "skills": [row, {"name": "bad", "tags": [42]}]}
    fetch = Mock(return_value=httpx.Response(200, json=response))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(tmp_path):
        assert [s.identifier for s in HermesIndexSource(GitHubAuth()).search("web")] == ["browse-sh/site"]
        assert _load_hermes_index() == {"version": 1, "skill_count": 1, "skills": [row]}
    fetch.assert_called_once()
    shared = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
    assert json.loads(shared.read_text())["skills"] == [row]


@pytest.mark.parametrize("field", ["identifier", "description", "source", "trust_level", "extra", "tags"])
def test_cached_catalog_distinguishes_missing_and_nullable_fields(tmp_path, field):
    kept = {"name": "東京", "repo": None, "path": None, "resolved_github_id": None}
    data = {"skills": [kept, {"name": "bad", field: None}]}
    with bind_profile_scope(tmp_path):
        shared = skills_hub_search._hermes_index_cache_file()
        shared.parent.mkdir(parents=True)
        shared.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        assert _load_hermes_index() == {"skills": [kept], "skill_count": 1}


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_legacy_encoded_catalog_still_loads_offline(tmp_path, monkeypatch, encoding):
    data = {"skills": [{"name": "café", "tags": ["🎨"]}]}
    fetch = Mock(side_effect=AssertionError("fresh catalog triggered a request"))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(tmp_path):
        shared = skills_hub_search._hermes_index_cache_file()
        shared.parent.mkdir(parents=True)
        shared.write_text(json.dumps(data, ensure_ascii=False), encoding=encoding)
        assert _load_hermes_index() == data


def test_cached_search_ranks_late_matches_before_limiting_and_preserves_ties(tmp_path):
    rows = [
        {"name": "other", "description": "Web", "tags": ["Server", "tools"]},
        {"name": "cobweb"},
        {"name": "my web app"},
        {"name": "builder", "extra": {"provider": "Web Studio"}},
        {"name": "browser", "extra": {"provider": "WEB"}},
        {"name": "web-1"},
        {"name": "web-2"},
        {"name": "web-3"},
        {"name": "Web"},
    ]
    with bind_profile_scope(tmp_path):
        shared = skills_hub_search._hermes_index_cache_file()
        shared.parent.mkdir(parents=True)
        shared.write_text(json.dumps({"skills": rows}))
        index = HermesIndexSource(GitHubAuth())
        assert [hit.name for hit in index.search("WEB", limit=3)] == ["Web", "web-1", "web-2"]
        assert [hit.name for hit in index.search("web")] == [
            "Web", "web-1", "web-2", "web-3", "browser", "my web app", "builder", "cobweb", "other",
        ]
        assert [hit.name for hit in index.search("web server")] == ["other"]
        assert [hit.name for hit in index.search("web", limit=1, provider_filter="web")] == ["browser"]
        assert [hit.name for hit in index.search("", limit=1, provider_filter="web")] == ["browser"]


def test_boolean_skill_count_is_corrected(tmp_path, monkeypatch):
    response = {"skill_count": True, "skills": [{"name": "example"}]}
    fetch = Mock(return_value=httpx.Response(200, json=response))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(tmp_path):
        catalog = _load_hermes_index()
    assert type(catalog["skill_count"]) is int
    assert catalog["skill_count"] == 1


@pytest.mark.platforms("posix")
def test_cleanup_skips_redirected_cache_directories(tmp_path, monkeypatch):
    root = tmp_path / "custom"
    outside = _seed_legacy_catalog(tmp_path / "other", "outside")
    profile = root / "profiles" / "linked"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}")
    (profile / "skills").symlink_to(outside.parents[2], target_is_directory=True)
    catalog = {"skills": [{"name": "public"}]}
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", Mock(return_value=httpx.Response(200, json=catalog)))
    with bind_profile_scope(profile):
        assert _load_hermes_index() == catalog
        assert _load_hermes_index() == catalog
    assert outside.is_file()


def test_only_public_catalog_is_shared_within_one_root(tmp_path, monkeypatch):
    root = tmp_path / "custom"
    first = root / "profiles" / "first"
    second = root / "profiles" / "second"
    first.mkdir(parents=True)
    second.mkdir()
    fetch = Mock(side_effect=[
        httpx.Response(200, json={"skills": [{"name": "public"}]}),
        httpx.Response(200, json={"skills": [{"name": "other"}]}),
    ])
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)

    with bind_profile_scope(first):
        assert HermesIndexSource(GitHubAuth()).search("public")[0].name == "public"
        hub._write_index_cache("tap", ["private"])
        hub.HubLockFile().save({"installed": {"local": {}}})
        hub.TapsManager().add("org/private")

    for home in (second, root):
        with bind_profile_scope(home):
            assert hub._read_index_cache("tap") is None
            assert not hub.HubLockFile().load()["installed"]
            assert not hub.TapsManager().list_taps()
            assert [s.name for s in HermesIndexSource(GitHubAuth()).search("")] == ["public"]
    fetch.assert_called_once()
    with bind_profile_scope(tmp_path / "other"):
        assert [s.name for s in HermesIndexSource(GitHubAuth()).search("")] == ["other"]


@pytest.mark.parametrize("scenario", ["cold", "stale", "failed-refresh"])
def test_simultaneous_profile_searches_download_catalog_once(tmp_path, monkeypatch, scenario):
    contended = watch_file_lock_contention(monkeypatch)
    started, release = threading.Event(), threading.Event()
    catalog = {"skills": [{"name": "shared"}]}
    previous = {"skills": [{"name": "old"}]}
    if scenario != "cold":
        shared = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
        shared.parent.mkdir(parents=True)
        shared.write_text(json.dumps(previous))
        os.utime(shared, (1, 1))

    def download(*args, **kwargs):
        started.set()
        assert release.wait(15)
        if scenario == "failed-refresh":
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json=catalog)

    def search(name):
        home = tmp_path / "profiles" / name
        home.mkdir(parents=True)
        with bind_profile_scope(home):
            return _load_hermes_index()

    fetch = Mock(side_effect=download)
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(search, "first")
        try:
            assert started.wait(10)
            second = pool.submit(search, "second")
            # A single failed lock attempt could still return stale data immediately.
            # Keep the writer parked until the reader actually retries.
            for _ in range(2):
                wait_until(lambda: contended.is_set() or fetch.call_count > 1 or second.done())
                assert contended.is_set()
                contended.clear()
        finally:
            release.set()
        expected = previous if scenario == "failed-refresh" else catalog
        assert first.result() == second.result() == expected
    expected_calls = len(HERMES_INDEX_URLS) if scenario == "failed-refresh" else 1
    assert fetch.call_count == expected_calls


@pytest.mark.parametrize("has_cache, wait_limit", [(True, 15), (False, 30)])
def test_other_process_respects_bounded_wait(tmp_path, monkeypatch, has_cache, wait_limit):
    previous = {"skills": [{"name": "cached"}]} if has_cache else None
    if previous:
        shared = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
        shared.parent.mkdir(parents=True)
        shared.write_text(json.dumps(previous))
        os.utime(shared, (1, 1))
    other = tmp_path / "profiles" / "other"
    other.mkdir(parents=True)

    def download(*args, **kwargs):
        # Keep the real cross-process lock held, advancing only the reader's
        # clock so both timeout paths run without a wall-clock race.
        reader = """
import json
from unittest.mock import patch
import pytest
from hermes_cli import auth
from tests._fixtures.fake_clock import FakeClock
from tools import skills_hub_search
clock = FakeClock(pytest.MonkeyPatch(), monotonic_now=0)
clock.install(auth, skills_hub_search)
with patch("tools.skills_hub_http._skills_hub_http_get", side_effect=AssertionError("duplicate download")):
    print(json.dumps([skills_hub_search._load_hermes_index(), clock.monotonic_now]))
"""
        output = subprocess.check_output([sys.executable, "-c", reader], timeout=15,
                                         env={**os.environ, "HERMES_HOME": str(other)})
        result, elapsed = json.loads(output)
        assert result == previous
        assert elapsed == pytest.approx(wait_limit, abs=0.1)
        return httpx.Response(200, json={"skills": [{"name": "updated"}]})

    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", download)
    with bind_profile_scope(tmp_path):
        assert _load_hermes_index() == {"skills": [{"name": "updated"}]}


def test_search_reports_fast_source_first_but_merges_in_priority_order():
    first, second = Mock(), Mock()
    first.source_id.return_value = "first"
    second.source_id.return_value = "second"
    preferred, other = Mock(source="first"), Mock(source="second")
    second.search.return_value = [other]
    reported = threading.Event()
    progress = []

    def wait_for_second(*args, **kwargs):
        assert reported.wait(5)
        return [preferred]

    def on_done(source_id, count):
        progress.append((source_id, count))
        reported.set()

    first.search.side_effect = wait_for_second
    results, _, timed_out = parallel_search_sources([first, second], query="web", on_source_done=on_done)
    assert not timed_out
    assert progress == [("second", 1), ("first", 1)]
    assert results == [preferred, other]


def test_search_deadline_includes_catalog_load_and_keeps_fast_results(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def stalled_load():
        started.set()
        assert release.wait(10)
        return {"skills": [{"name": "late"}]}

    monkeypatch.setattr(skills_hub_search, "_load_hermes_index", stalled_load)
    index = HermesIndexSource(GitHubAuth())
    official, registry = Mock(), Mock()
    official.source_id.return_value = "official"
    official.search.return_value = [Mock(name="local", source="official")]
    registry.source_id.return_value = "lobehub"
    progress = Mock()

    with ThreadPoolExecutor(max_workers=1) as pool:
        search = pool.submit(parallel_search_sources, [index, official, registry], query="skill",
                             overall_timeout=0.5, on_source_done=progress)
        try:
            assert started.wait(3)
            results, counts, timed_out = search.result(timeout=3)
        finally:
            release.set()
    assert results == official.search.return_value
    assert counts == {"official": 1}
    assert timed_out == ["hermes-index"]
    progress.assert_called_once_with("official", 1)
    registry.search.assert_not_called()


@pytest.mark.parametrize("query", ["", "skill"])
def test_unavailable_catalog_still_searches_registries_once(monkeypatch, query):
    monkeypatch.setattr(skills_hub_search, "_load_hermes_index", lambda: None)
    index = HermesIndexSource(GitHubAuth())
    github, registry = Mock(), Mock()
    github.source_id.return_value = "github"
    github.search.return_value = []
    registry.source_id.return_value = "lobehub"
    registry.search.return_value = [Mock(name="direct", source="lobehub")]
    independent = Mock()
    independent.source_id.return_value = "browse-sh"
    independent.search.return_value = [Mock(name="site", source="browse-sh")]

    results, counts, timed_out = parallel_search_sources([index, github, registry, independent], query=query)
    assert results == registry.search.return_value + independent.search.return_value
    assert counts == {"hermes-index": 0, "github": 0, "lobehub": 1, "browse-sh": 1}
    assert not timed_out
    github.search.assert_called_once()
    registry.search.assert_called_once()


def test_failed_refresh_cools_down_across_profiles_then_retries(tmp_path, monkeypatch):
    legacy = _seed_legacy_catalog(tmp_path, "work")
    catalog = {"skills": [{"name": "recovered"}]}
    fetch = Mock(side_effect=[*(httpx.ConnectError("offline") for _ in HERMES_INDEX_URLS), httpx.Response(200, json=catalog)])
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)
    with bind_profile_scope(tmp_path):
        assert _load_hermes_index() is None
    with bind_profile_scope(tmp_path / "profiles" / "work"):
        assert _load_hermes_index() == {"skills": [{"name": "legacy"}]}
        assert fetch.call_count == len(HERMES_INDEX_URLS)
        assert legacy.exists()
        clock = Mock()
        clock.time.return_value = time.time() + 61
        monkeypatch.setattr(hub, "time", clock)
        assert _load_hermes_index() == catalog
    assert fetch.call_count == len(HERMES_INDEX_URLS) + 1
    assert not legacy.exists()


def test_offline_upgrade_keeps_legacy_cache_local(tmp_path, monkeypatch):
    first = tmp_path / "profiles" / "first"
    second = tmp_path / "profiles" / "second"
    legacy = _seed_legacy_catalog(tmp_path, "first")
    second.mkdir()
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", Mock(side_effect=httpx.ConnectError("offline")))

    with bind_profile_scope(first):
        assert _load_hermes_index() == {"skills": [{"name": "legacy"}]}
    assert legacy.is_file()
    with bind_profile_scope(second):
        assert _load_hermes_index() is None


@pytest.mark.parametrize("corrupt, expected", [(False, "legacy"), (True, "shared")])
def test_stale_fallback_prefers_newest_usable_copy(tmp_path, monkeypatch, corrupt, expected):
    local = _seed_legacy_catalog(tmp_path, "work")
    shared = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
    shared.parent.mkdir(parents=True)
    shared.write_text('{"skills": [{"name": "shared"}]}')
    if corrupt:
        local.write_text("{")
    os.utime(shared, (1, 1))
    os.utime(local, (100, 100))
    fetch = Mock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)

    with bind_profile_scope(tmp_path / "profiles" / "work"):
        assert _load_hermes_index() == {"skills": [{"name": expected}]}
        assert _load_hermes_index() == {"skills": [{"name": expected}]}
    assert fetch.call_count == len(HERMES_INDEX_URLS)
    assert local.is_file()


@pytest.mark.parametrize("skills", [
    None, [], [None], [{}],
    pytest.param([{"name": "valid"}, None, {}], id="majority-invalid"),
    pytest.param([{"name": " "}], id="blank-name"),
    pytest.param([{"name": "broken", "identifier": []}], id="bad-identifier"),
    pytest.param([{"name": "broken", "tags": None}], id="bad-tags"),
    pytest.param([{"name": "broken", "tags": [None]}], id="bad-tag"),
    pytest.param([{"name": "broken", "extra": ["bad"]}], id="bad-extra"),
    pytest.param([{"name": "broken", "path": 42}], id="bad-path"),
])
def test_failed_refresh_preserves_shared_catalog(tmp_path, monkeypatch, skills):
    profile = tmp_path / "profiles" / "work"
    legacy = _seed_legacy_catalog(tmp_path, "work")
    idle = _seed_legacy_catalog(tmp_path, "idle")
    catalog = {"skills": [{"name": "cached"}]}
    cache = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps(catalog), encoding="utf-8")
    os.utime(cache, (1, 1))
    fetch = Mock(return_value=httpx.Response(200, json={"skills": skills}))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)

    with bind_profile_scope(profile):
        assert [s.name for s in HermesIndexSource(GitHubAuth()).search("cached")] == ["cached"]
        assert _load_hermes_index() == catalog
    assert fetch.call_count == len(HERMES_INDEX_URLS)
    assert json.loads(cache.read_text(encoding="utf-8")) == catalog
    assert legacy.is_file()
    assert idle.is_file()


@pytest.mark.parametrize("skills", [[], [None]])
def test_invalid_shared_cache_cannot_hide_offline_profile_copy(tmp_path, monkeypatch, skills):
    legacy = _seed_legacy_catalog(tmp_path, "work")
    cache = tmp_path / "skills" / ".hub" / "index-cache" / "hermes-index.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"skills": skills}), encoding="utf-8")
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", Mock(side_effect=httpx.ConnectError("offline")))

    with bind_profile_scope(tmp_path / "profiles" / "work"):
        assert [s.name for s in HermesIndexSource(GitHubAuth()).search("")] == ["legacy"]
    assert legacy.is_file()


def test_truncated_catalog_preserves_profile_copy(tmp_path, monkeypatch):
    legacy = _seed_legacy_catalog(tmp_path, "work")
    truncated = {"skill_count": 100, "skills": [{"name": "fragment"}]}
    fetch = Mock(return_value=httpx.Response(200, json=truncated))
    monkeypatch.setattr(skills_hub_http, "_skills_hub_http_get", fetch)

    with bind_profile_scope(tmp_path / "profiles" / "work"):
        assert _load_hermes_index() == {"skills": [{"name": "legacy"}]}
    assert legacy.is_file()
