"""Skills Hub discovery: the centralized Hermes index fetch (cached, stale-
fallback), the source router, and parallel/unified search across source
adapters.

Only the public index is shared across profiles under one Hermes root.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any, Optional

import httpx

from agent.daemon_pool import DaemonThreadPoolExecutor
from hermes_constants import PROFILE_ID_RE, get_hermes_home, named_profile_is_live, profile_layout_root
from tools import skills_hub_http
from tools.skills_hub import TapsManager, _hub_file_lock, _index_cache_dir, _read_json_if_fresh
from tools.skills_hub_clawhub import ClawHubSource
from tools.skills_hub_github import GitHubAuth, GitHubSource, _filter_results_by_provider, _provider_filter_of
from tools.skills_hub_models import SkillMeta, SkillSource, TRUST_RANK, _dedupe_by_trust
from tools.skills_hub_official import HermesIndexSource, OptionalSkillSource
from tools.skills_hub_skillssh import SkillsShSource
from tools.skills_hub_sources import BrowseShSource, LobeHubSource, UrlSource, WellKnownSkillSource
from utils import atomic_json_write

# Log-record parity with the origin module.
logger = logging.getLogger("tools.skills_hub")

# Tried in order. deploy-site.yml mirrors the docs feed to hermes-assets after each push or
# dispatch deploy on main (the scheduled skills-index refresh is a dispatch).
HERMES_INDEX_URLS = (
    "https://hermes-assets.nousresearch.com/api/skills-index.json",
    "https://hermes-agent.nousresearch.com/docs/api/skills-index.json",
)
HERMES_INDEX_TTL = 6 * 3600  # 6 hours
_INDEX_HTTP_TIMEOUT = 15.0
_INDEX_RETRY_SECONDS = 60
_INDEX_PATH = Path("skills", ".hub", "index-cache", "hermes-index.json")
_INDEX_LOCK_HOLDER = threading.local()


def _hermes_index_cache_file() -> Path:
    # Reuse the default profile's existing file under the guarded .hub tree.
    # Never share the directory itself: other entries can come from private taps.
    return profile_layout_root(get_hermes_home()) / _INDEX_PATH


def _valid_catalog_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    for field in ("identifier", "description", "source", "trust_level"):
        if field in entry and not isinstance(entry[field], str):
            return False
    for field in ("repo", "path", "resolved_github_id"):
        if entry.get(field) is not None and not isinstance(entry[field], str):
            return False
    if "extra" in entry and not isinstance(entry["extra"], dict):
        return False
    tags = entry.get("tags", [])
    return isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)


def _as_catalog(data: object) -> Optional[dict]:
    """Tolerate bad upstream metadata without replacing a good index with a fragment."""
    if not isinstance(data, dict):
        return None
    skills = data.get("skills")
    if not isinstance(skills, list) or not skills:
        return None
    valid = [entry for entry in skills if _valid_catalog_entry(entry)]
    # Losing a majority of the advertised catalog suggests a broken feed or incompatible format.
    count = data.get("skill_count", len(skills))
    if type(count) is not int:
        count = 0
    if len(valid) * 2 < max(count, len(skills)):
        return None
    if len(valid) == len(skills) == count:
        return data
    return {**data, "skills": valid, "skill_count": len(valid)}


def _remove_legacy_catalog(root: Path, profile: Path, shared: Path) -> None:
    legacy = profile / _INDEX_PATH
    try:
        if not legacy.is_file() or legacy.samefile(shared):
            return
        # A linked profile, skills tree or cache may belong to a different installation.
        expected = root.resolve(strict=True) / "profiles" / profile.name / _INDEX_PATH
        if legacy.resolve(strict=True) == expected:
            legacy.unlink()
    except (OSError, RuntimeError) as exc:
        logger.debug("Could not retire legacy Skills Hub catalog %s: %s", legacy, exc)


def _prune_legacy_catalogs(shared: Path, *, refreshed: bool) -> None:
    """On a hit check only the caller. Sweep all live profiles after a shared refresh."""
    home = get_hermes_home()
    root = profile_layout_root(home)
    if home != root:
        _remove_legacy_catalog(root, home, shared)
    if not refreshed:
        return
    try:
        for profile in (root / "profiles").iterdir():
            if profile == home or profile.name == "default" or not PROFILE_ID_RE.fullmatch(profile.name):
                continue
            if named_profile_is_live(profile):
                _remove_legacy_catalog(root, profile, shared)
    except FileNotFoundError:
        return  # A single-profile installation may have no profiles directory.
    except OSError as exc:
        logger.debug("Could not enumerate profiles for Skills Hub cache cleanup: %s", exc)


def _cached_catalog(paths: tuple[Path, ...], *, allow_stale: bool = False) -> Optional[dict]:
    """Prefer fresh shared data. For stale fallback, try the newest copy first."""
    if allow_stale and len(paths) == 2:
        shared, local = paths
        # If either file is missing, the read loop will try the other one.
        with suppress(OSError):
            if local.stat().st_mtime_ns > shared.stat().st_mtime_ns:
                paths = (local, shared)
    ttl = float("inf") if allow_stale else HERMES_INDEX_TTL
    for path in paths:
        cached = _as_catalog(_read_json_if_fresh(path, ttl))
        if cached is not None:
            if not allow_stale and len(paths) > 1 and path == paths[0]:
                _prune_legacy_catalogs(path, refreshed=False)
            return cached
    return None


def _lock_catalog(stack: ExitStack, paths: tuple[Path, ...], timeout: float) -> None:
    for path in paths:
        try:
            stack.enter_context(_hub_file_lock(path, _INDEX_LOCK_HOLDER, timeout))
            return
        except TimeoutError:
            raise  # The shared writer owns the refresh, even if we could lock locally.
        except OSError as exc:
            logger.debug("Could not lock Skills Hub catalog %s: %s", path, exc)


def _write_catalog_cache(paths: tuple[Path, ...], data: dict | bool) -> Optional[Path]:
    """Try the profile's own cache if its installation is mounted read-only."""
    for path in paths:
        try:
            atomic_json_write(path, data, indent=None, separators=(",", ":"))
            return path
        except OSError as exc:
            logger.debug("Could not write Skills Hub cache %s: %s", path, exc)
    return None


def _refresh_catalog(paths: tuple[Path, ...]) -> Optional[dict]:
    # A previous writer may have finished (successfully or otherwise) while we waited.
    cached = _cached_catalog(paths)
    if cached is not None:
        return cached
    failures = tuple(path.with_suffix(".failed") for path in paths)
    if any(_read_json_if_fresh(path, _INDEX_RETRY_SECONDS) is True for path in failures):
        return _cached_catalog(paths, allow_stale=True)
    data = _fetch_hermes_index()
    if data is None:
        # A single lookup exhausting its budget is not a shared network failure.
        skills_hub_http.lookup_timeout()
        # Keep the catalog's mtime intact: an offline result must not restart its six-hour TTL.
        _write_catalog_cache(failures, True)
        return _cached_catalog(paths, allow_stale=True)
    if _write_catalog_cache(paths, data) == paths[0]:
        _prune_legacy_catalogs(paths[0], refreshed=True)
    return data


def _load_hermes_index() -> Optional[dict]:
    """Reuse one public catalog per root, including across CLI and desktop processes."""
    shared = _hermes_index_cache_file()
    local = _index_cache_dir() / _INDEX_PATH.name
    paths = (shared,) if local == shared else (shared, local)
    cached = _cached_catalog(paths)
    if cached is not None:
        return cached
    with ExitStack() as stack:
        # Give a normal refresh time to finish before serving stale data. Only
        # callers without a usable copy spend the rest of the cold-start budget.
        started = time.monotonic()
        for budget in (_INDEX_HTTP_TIMEOUT, skills_hub_http.HUB_LOOKUP_TIMEOUT):
            remaining = skills_hub_http.lookup_timeout(started + budget - time.monotonic())
            try:
                _lock_catalog(stack, paths, remaining)
            except TimeoutError:
                cached = _cached_catalog(paths, allow_stale=True)
                if cached is not None:
                    return cached
            else:
                return _refresh_catalog(paths)
        return None


def _fetch_hermes_index_url(url: str, *, budget: float) -> Optional[dict]:
    """Fetch the centralized skills index from one ``url``, or None on any failure.

    Brotli is deliberately NOT negotiated: the index is tens of MB and httpx's
    streaming Brotli decoder (brotlicffi, pinned for Discord attachments) raises
    DecodingError on payloads this size — which surfaced as a silently empty
    Skills Hub. gzip/deflate first; the identity retry covers proxies that
    ignore the header and return Brotli anyway.
    """
    deadline = time.monotonic() + budget
    for accept_encoding in ("gzip, deflate", "identity"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            resp = skills_hub_http._skills_hub_http_get(
                url, timeout=remaining,
                headers={"Accept-Encoding": accept_encoding},
            )
            if resp.status_code != 200:
                logger.debug("Hermes index fetch from %s returned %d", url, resp.status_code)
                return None
            return _as_catalog(resp.json())
        except httpx.DecodingError as e:
            logger.debug("Hermes index decode failed (%s, Accept-Encoding=%s): %s", url, accept_encoding, e)
        except (httpx.HTTPError, ValueError) as e:  # ValueError: bad JSON or bad UTF-8
            logger.debug("Hermes index fetch from %s failed: %s", url, e)
            return None
    return None


def _fetch_hermes_index() -> Optional[dict]:
    """Fetch the centralized skills index from the first of ``HERMES_INDEX_URLS`` that answers."""
    per_url_budget = _INDEX_HTTP_TIMEOUT / len(HERMES_INDEX_URLS)
    return next((d for url in HERMES_INDEX_URLS if (d := _fetch_hermes_index_url(url, budget=per_url_budget)) is not None), None)


# External API sources the centralized index already covers; skipped when the
# index is available and no source filter is active (~70 GitHub calls/search
# for unauthenticated users otherwise).
_API_SOURCE_IDS = frozenset({"github", "skills-sh", "clawhub", "lobehub", "well-known"})
# Consulted only when the index answered a non-empty query with nothing: the
# index is rebuilt asynchronously and lags the registries, so a skill that is
# live on skills.sh may not be in it yet. GitHub stays out — one miss (a typo)
# would burn an unauthenticated user's whole hourly GitHub budget.
_INDEX_MISS_FALLBACK_IDS = _API_SOURCE_IDS - {"github"}
# Cap on the fallback pass. ClawHub can take minutes; without its own budget
# every unfiltered miss (a typo) would stall CLI/TUI/dashboard for the callers'
# full 30 s ``overall_timeout`` where the index alone answered instantly.
_INDEX_MISS_FALLBACK_BUDGET = 8.0


def create_source_router(auth: Optional[GitHubAuth] = None) -> list[SkillSource]:
    """All configured source adapters, in priority order."""
    if auth is None:
        auth = GitHubAuth()
    return [
        OptionalSkillSource(auth=auth),   # official optional skills (highest priority)
        HermesIndexSource(auth=auth),     # centralized index (search + resolved install paths)
        SkillsShSource(auth=auth),
        WellKnownSkillSource(),
        UrlSource(),                      # direct HTTP(S) URL to a SKILL.md
        GitHubSource(auth=auth, extra_taps=TapsManager().list_taps()),
        ClawHubSource(),
        LobeHubSource(),
        BrowseShSource(),                 # browse.sh site-specific browser skills
    ]


def _search_one_source(
    src: SkillSource, query: str, limit: int, provider_filter: str = "",
) -> Optional[list[SkillMeta]]:
    """None means the index is unavailable, distinct from a successful search with no hits."""
    try:
        # This property can wait for a lock or download the entire catalog. It
        # must run in the same deadline-bound worker as the search itself.
        if src.source_id() == "hermes-index" and not getattr(src, "is_available", False):
            return None
        # These sources mix providers in one catalog. Narrow before their top-N
        # cut so another provider cannot crowd every requested match out.
        if provider_filter and isinstance(src, (HermesIndexSource, GitHubSource)):
            results = src.search(query, limit=limit, provider_filter=provider_filter)
        else:
            results = src.search(query, limit=limit)
        return _filter_results_by_provider(results, provider_filter) if provider_filter else results
    except Exception as e:
        logger.debug("Search failed for %s: %s", src.source_id(), e)
        return []


def _select_active_sources(
    sources: list[SkillSource], source_filter: str,
) -> tuple[list[SkillSource], list[SkillSource]]:
    """Split immediately searchable sources from registries covered by the index, without I/O."""
    if source_filter != "all" and not _provider_filter_of(source_filter):
        return [src for src in sources if src.source_id() in (source_filter, "official")], []
    if not any(src.source_id() == "hermes-index" for src in sources):
        return sources, []
    active = [src for src in sources if src.source_id() not in _API_SOURCE_IDS]
    deferred = [src for src in sources if src.source_id() in _API_SOURCE_IDS]
    return active, deferred


def _fan_out(
    active: list[SkillSource], deferred: list[SkillSource], query: str,
    per_source_limits: dict[str, int], provider_filter: str, deadline: float,
    on_source_done: Optional[Any], all_results: list[SkillMeta], source_counts: dict[str, int],
    timed_out_ids: list[str],
) -> list[SkillSource]:
    """Collect results until the deadline and return registries eligible for an index-miss retry."""
    if not active or time.monotonic() >= deadline:
        timed_out_ids.extend(src.source_id() for src in active)
        return []
    # A context manager would join slow workers at shutdown and defeat the deadline.
    pool = DaemonThreadPoolExecutor(max_workers=min(len(active) + len(deferred), 8))
    pending = {}

    def submit(batch: list[SkillSource]) -> None:
        for src in batch:
            sid = src.source_id()
            limit = per_source_limits.get(sid, 50)
            pending[pool.submit(_search_one_source, src, query, limit, provider_filter)] = sid

    try:
        submit(active)
        while pending:
            done, _ = wait(pending, timeout=deadline - time.monotonic(), return_when=FIRST_COMPLETED)
            if not done:
                timed_out_ids.extend(pending.values())
                logger.debug("Skills browse timed out waiting for: %s", ", ".join(pending.values()))
                break
            for future in done:
                sid = pending.pop(future)
                results = future.result()
                if results is None:
                    # Offline or invalid index: start the full registry search
                    # now, even if an independent source is still running.
                    if sid == "hermes-index" and time.monotonic() < deadline:
                        submit(deferred)
                        deferred = []
                    results = []
                source_counts[sid] = len(results)
                all_results.extend(results)
                if on_source_done:
                    with suppress(Exception):
                        on_source_done(sid, len(results))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return deferred


def parallel_search_sources(
    sources: list[SkillSource], query: str = "", per_source_limits: Optional[dict[str, int]] = None,
    source_filter: str = "all", overall_timeout: float = skills_hub_http.HUB_LOOKUP_TIMEOUT,
    on_source_done: Optional[Any] = None,
) -> tuple[list[SkillMeta], dict[str, int], list[str]]:
    """Search all sources in parallel with an overall timeout.

    Returns ``(all_results, source_counts, timed_out_ids)``. *on_source_done*
    is an optional ``(source_id, count) -> None`` progress callback. Under a
    provider filter every source's results are narrowed before they are
    counted and merged, so callers need no provider logic of their own.

    When the centralized index stood in for the external registries and found
    nothing for a non-empty query, those registries are queried within the
    same ``overall_timeout`` — capped at ``_INDEX_MISS_FALLBACK_BUDGET`` so a
    slow registry cannot turn an instant index miss into a 30 s stall — so
    every caller (CLI, TUI gateway, dashboard) still finds skills the index
    has not picked up yet.
    """
    deadline = time.monotonic() + skills_hub_http.lookup_timeout(overall_timeout)
    per_source_limits = per_source_limits or {}
    active, deferred = _select_active_sources(sources, source_filter)
    provider_filter = _provider_filter_of(source_filter)
    all_results: list[SkillMeta] = []
    source_counts: dict[str, int] = {}
    timed_out_ids: list[str] = []
    skipped = _fan_out(active, deferred, query, per_source_limits, provider_filter, deadline,
                       on_source_done, all_results, source_counts, timed_out_ids)
    # Only a completed, unfiltered miss warrants another pass. A timed-out
    # index has no count, and these registries carry no provider metadata.
    if (skipped and query.strip() and not provider_filter
            and source_counts.get("hermes-index") == 0 and time.monotonic() < deadline):
        fallback = [src for src in skipped if src.source_id() in _INDEX_MISS_FALLBACK_IDS]
        fallback_deadline = min(deadline, time.monotonic() + _INDEX_MISS_FALLBACK_BUDGET)
        _fan_out(fallback, [], query, per_source_limits, provider_filter, fallback_deadline,
                 on_source_done, all_results, source_counts, timed_out_ids)
    return all_results, source_counts, timed_out_ids


def unified_search(query: str, sources: list[SkillSource],
                   source_filter: str = "all", limit: int = 10) -> list[SkillMeta]:
    """Search all sources (in parallel) and merge results."""
    all_results, _, _ = parallel_search_sources(sources, query=query, source_filter=source_filter)
    deduped = _dedupe_by_trust(all_results)
    # Stable-sort by trust before truncating so the limit cut never drops a
    # builtin/official entry because a high-volume community source finished
    # first; insertion order is preserved within each rank.
    deduped.sort(key=lambda r: -TRUST_RANK.get(r.trust_level, 0))
    return deduped[:limit]
