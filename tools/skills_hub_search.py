"""Skills Hub discovery: the centralized Hermes index fetch (cached, revalidated
with ``If-None-Match``, stale-fallback), the source router, and parallel/unified
search across source adapters.

Only the public index is shared across profiles under one Hermes root.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from agent.daemon_pool import DaemonThreadPoolExecutor
from agent.deadline import DeadlineExpired
from hermes_constants import PROFILE_ID_RE, get_hermes_home, named_profile_is_live, profile_layout_root
from tools import skills_hub_http
from tools.skill_revocation import SkillRevoked
from tools.skills_hub import TapsManager, _hub_file_lock, _index_cache_dir, _read_json_if_fresh
from tools.skills_hub_clawhub import ClawHubSource
from tools.skills_hub_github import GitHubAuth, GitHubSource, _filter_results_by_provider, _provider_filter_of
from tools.skills_hub_models import SkillMeta, SkillSource, TRUST_RANK, _dedupe_by_trust
from tools.skills_hub_official import HermesIndexSource, OptionalSkillSource
from tools.skills_hub_skillssh import SkillsShSource
from tools.skills_hub_sources import BrowseShSource, LobeHubSource, UrlSource, WellKnownSkillSource
from utils import atomic_json_write, atomic_write_bytes, read_json_or_empty

# The OpenAI SDK's native JSON parser is normally preloaded by agent.jiter_preload.
try:
    import jiter
except (ImportError, OSError):
    jiter = None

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


@dataclass(frozen=True)
class _Validator:
    """The ETag ``url`` sent with the cached body, and when that URL last confirmed it."""
    url: str
    etag: str
    at: float
    sha256: str


@dataclass(frozen=True)
class _DiskCopy:
    path: Path
    body: dict
    confirmed_at: float
    validator: _Validator | None

    @property
    def fresh(self) -> bool:
        return time.time() - self.confirmed_at <= HERMES_INDEX_TTL


@dataclass(frozen=True)
class _Changed:
    """A 200 from ``url``: the index and the ETag that came with it ("" when none)."""
    body: dict
    etag: str
    url: str


@dataclass(frozen=True)
class _Unchanged:
    """A 304 to the ETag sent: the cached index is still that URL's current one."""


def _read_validator(path: Path) -> _Validator | None:
    raw = read_json_or_empty(path.with_suffix(".confirmed.json"))
    url, etag, at = raw.get("url"), raw.get("etag"), raw.get("at")
    if url not in HERMES_INDEX_URLS or not isinstance(at, (int, float)):
        return None
    if not isinstance(etag, str) or not etag or etag == "*" or not etag.isascii():
        return None
    digest = raw.get("sha256")
    return _Validator(url, etag, at, digest) if isinstance(digest, str) else None


def _write_confirmed(path: Path, url: str, etag: str, digest: str) -> bool:
    try:
        atomic_json_write(path.with_suffix(".confirmed.json"), {
            "url": url, "etag": etag, "at": time.time(), "sha256": digest,
        })
    except OSError as exc:
        logger.debug("Hermes index confirmation write failed: %s", exc)
        return False
    return True


_OPTIONAL_STRING = (str, type(None))


def _valid_catalog_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    name = entry.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    if not (isinstance(entry.get("identifier", ""), str)
            and isinstance(entry.get("description", ""), str)
            and isinstance(entry.get("source", ""), str)
            and isinstance(entry.get("trust_level", ""), str)
            and isinstance(entry.get("repo"), _OPTIONAL_STRING)
            and isinstance(entry.get("path"), _OPTIONAL_STRING)
            and isinstance(entry.get("resolved_github_id"), _OPTIONAL_STRING)):
        return False
    if "extra" in entry and not isinstance(entry["extra"], dict):
        return False
    if "tags" not in entry:
        return True
    tags = entry["tags"]
    if not isinstance(tags, list):
        return False
    for tag in tags:
        if not isinstance(tag, str):
            return False
    return True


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


def _decode_catalog(body: bytes) -> object:
    # Cache keys only: descriptions and identifiers are mostly unique. The standard
    # decoder also accepts legacy BOM-prefixed files and escaped lone surrogates.
    if jiter is not None:
        with suppress(ValueError):
            return jiter.from_json(body, cache_mode="keys")
    return json.loads(body)


def _read_disk_copy(path: Path, *, allow_stale: bool) -> _DiskCopy | None:
    try:
        mtime = path.stat().st_mtime
        validator = None
        if time.time() - mtime > HERMES_INDEX_TTL:
            validator = _read_validator(path)
            # Before taking the lock, avoid decoding tens of MB just to discard a stale hit.
            if not allow_stale and (not validator or time.time() - validator.at > HERMES_INDEX_TTL):
                return None
        body = path.read_bytes()
        data = _as_catalog(_decode_catalog(body))
    except (OSError, ValueError):
        return None
    if data is None:
        return None
    # An independent writer can replace either file. Confirm only the exact bytes parsed.
    if validator and hashlib.sha256(body).hexdigest() != validator.sha256:
        validator = None
    return _DiskCopy(path, data, validator.at if validator else mtime, validator)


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


def _cached_catalog(paths: tuple[Path, ...], *, allow_stale: bool = False) -> _DiskCopy | None:
    """Prefer fresh shared data, then fresh local, then the most recently confirmed usable copy."""
    newest = None
    for path in paths:
        copy = _read_disk_copy(path, allow_stale=allow_stale)
        if copy is None:
            continue
        if copy.fresh:
            if len(paths) > 1 and path == paths[0]:
                _prune_legacy_catalogs(path, refreshed=False)
            return copy
        if allow_stale and (newest is None or copy.confirmed_at > newest.confirmed_at):
            newest = copy
    return newest


def _lock_catalog(stack: ExitStack, paths: tuple[Path, ...], timeout: float) -> None:
    for path in paths:
        try:
            stack.enter_context(_hub_file_lock(path, _INDEX_LOCK_HOLDER, timeout))
            return
        except TimeoutError:
            raise  # The shared writer owns the refresh, even if we could lock locally.
        except OSError as exc:
            logger.debug("Could not lock Skills Hub catalog %s: %s", path, exc)


def _write_catalog_cache(paths: tuple[Path, ...], data: bytes) -> Optional[Path]:
    """Try the profile's own cache if its installation is mounted read-only."""
    for path in paths:
        try:
            atomic_write_bytes(path, data)
            return path
        except OSError as exc:
            logger.debug("Could not write Skills Hub cache %s: %s", path, exc)
    return None


def _refresh_catalog(paths: tuple[Path, ...]) -> Optional[dict]:
    # A previous writer may have finished (successfully or otherwise) while we waited.
    cached = _cached_catalog(paths, allow_stale=True)
    if cached and cached.fresh:
        return cached.body
    failures = tuple(path.with_suffix(".failed") for path in paths)
    if any(_read_json_if_fresh(path, _INDEX_RETRY_SECONDS) is True for path in failures):
        return cached.body if cached else None
    validator = cached.validator if cached else None
    outcome = _fetch_hermes_index(validator)
    if isinstance(outcome, _Unchanged) and validator and cached:
        confirmed = _write_confirmed(cached.path, validator.url, validator.etag, validator.sha256)
        if cached.path == paths[0]:
            if confirmed:
                _prune_legacy_catalogs(cached.path, refreshed=True)
            elif len(paths) > 1:
                # The shared volume may be read-only. Keep the next lookup off the network.
                _store_catalog(paths[1:], _Changed(cached.body, validator.etag, validator.url))
        return cached.body
    if not isinstance(outcome, _Changed):
        # A single lookup exhausting its budget is not a shared network failure.
        skills_hub_http.lookup_timeout()
        # Keep the catalog's mtime intact: an offline result must not restart its six-hour TTL.
        _write_catalog_cache(failures, b"true")
        return cached.body if cached else None
    if _store_catalog(paths, outcome) == paths[0]:
        _prune_legacy_catalogs(paths[0], refreshed=True)
    return outcome.body


def _store_catalog(paths: tuple[Path, ...], outcome: _Changed) -> Path | None:
    # Hash the same bytes we publish, even when a confirmed fallback is re-encoded locally.
    body = json.dumps(outcome.body, separators=(",", ":")).encode()
    written = _write_catalog_cache(paths, body)
    if written is not None:
        _write_confirmed(written, outcome.url, outcome.etag, hashlib.sha256(body).hexdigest())
    return written


def _load_hermes_index() -> Optional[dict]:
    """Reuse one public catalog per root, including across CLI and desktop processes."""
    shared = _hermes_index_cache_file()
    local = _index_cache_dir() / _INDEX_PATH.name
    paths = (shared,) if local == shared else (shared, local)
    cached = _cached_catalog(paths)
    if cached is not None:
        return cached.body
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
                    return cached.body
            else:
                return _refresh_catalog(paths)
        return None


def _fetch_hermes_index_url(url: str, *, budget: float, etag: str = "") -> _Changed | _Unchanged | None:
    """Fetch the centralized skills index from one ``url`` (conditional on ``etag``), or None on failure.

    Brotli is deliberately NOT negotiated: the index is tens of MB and httpx's
    streaming Brotli decoder (brotlicffi, pinned for Discord attachments) raises
    DecodingError on payloads this size — which surfaced as a silently empty
    Skills Hub. gzip/deflate first; the identity retry covers proxies that
    ignore the header and return Brotli anyway.
    """
    deadline = time.monotonic() + budget
    # A weak ETag (W/"...", which CDN77 sends with gzip) goes back byte for byte.
    conditional = {"If-None-Match": etag} if etag else {}
    for accept_encoding in ("gzip, deflate", "identity"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            resp = skills_hub_http._skills_hub_http_get(
                url, timeout=remaining,
                headers={**conditional, "Accept-Encoding": accept_encoding},
            )
            if resp.status_code == 304 and etag:
                return _Unchanged()
            if resp.status_code != 200:
                logger.debug("Hermes index fetch from %s returned %d", url, resp.status_code)
                return None
            data = _as_catalog(resp.json())
            if data is None:
                return None
            new_etag = resp.headers.get("ETag")
            return _Changed(data, new_etag if isinstance(new_etag, str) else "", url)
        except httpx.DecodingError as e:
            logger.debug("Hermes index decode failed (%s, Accept-Encoding=%s): %s", url, accept_encoding, e)
        except (httpx.HTTPError, ValueError) as e:  # ValueError: bad JSON or bad UTF-8
            logger.debug("Hermes index fetch from %s failed: %s", url, e)
            return None
    return None


def _fetch_hermes_index(validator: _Validator | None) -> _Changed | _Unchanged | None:
    """Each host receives only the ETag it issued for this copy."""
    per_url_budget = _INDEX_HTTP_TIMEOUT / len(HERMES_INDEX_URLS)
    for url in HERMES_INDEX_URLS:
        etag = validator.etag if validator and validator.url == url else ""
        outcome = _fetch_hermes_index_url(url, budget=per_url_budget, etag=etag)
        if outcome is not None:
            return outcome
    return None


# Registries Hermes never sources skills from: id -> (label, display form). The one place this
# policy lives: discovery drops them, cached index rows are filtered, and explicit requests are
# refused through the helpers below. Installed copies stay local and are no longer updated.
_UNSEARCHED_REGISTRIES = {
    SkillsShSource.SOURCE_ID: ("skills.sh", "skills-sh/<owner>/<repo>/<skill>"),
    ClawHubSource.SOURCE_ID: ("ClawHub", "clawhub/<slug>"),
}
# External API sources the centralized index already covers (coverage only, not
# policy: see _UNSEARCHED_REGISTRIES); skipped when the
# index is available and no source filter is active (~70 GitHub calls/search
# for unauthenticated users otherwise).
API_SOURCE_IDS = frozenset({"github", "lobehub", "well-known"})
# Consulted only when the index answered a non-empty query with nothing: the
# index is rebuilt asynchronously and lags the registries, so a skill that is
# live on one may not be in it yet. GitHub stays out — one miss (a typo)
# would burn an unauthenticated user's whole hourly GitHub budget.
_INDEX_MISS_FALLBACK_IDS = API_SOURCE_IDS - {"github"}
# Cap on the fallback pass. Without its own budget a slow registry would make
# every unfiltered miss (a typo) stall CLI/TUI/dashboard for the callers'
# full 30 s ``overall_timeout`` where the index alone answered instantly.
_INDEX_MISS_FALLBACK_BUDGET = 8.0


def _unsearched_entry(source: str) -> Optional[tuple[str, str]]:
    source_id = source.strip().lower()
    if f"{source_id}/" in SkillsShSource._ID_PREFIX_ALIASES:  # rows and users also write "skills.sh"
        source_id = SkillsShSource.SOURCE_ID
    return _UNSEARCHED_REGISTRIES.get(source_id)


def unsearched_registry(source: str) -> str:
    """Display name of the registry ``source`` names when Hermes does not search it, else ``""``."""
    entry = _unsearched_entry(source)
    return entry[0] if entry else ""


def unsearched_source_notice(source: str) -> str:
    """What to tell a user who asked to use an excluded registry; ``""`` otherwise."""
    entry = _unsearched_entry(source)
    if entry is None:
        return ""
    return f"Hermes no longer sources skills from {entry[0]}. Existing installed copies are left unchanged."


def source_refusal_notice(identifier: str, source_id: str = "") -> str:
    """Why Hermes will not source ``identifier`` at all; ``""`` when it may."""
    label = unsearched_registry(source_id)
    text = _trimmed(identifier or "")
    if not label:
        if text.startswith("@"):
            label = "ClawHub"
        elif text.lower().startswith(("http://", "https://")):
            host = (urlsplit(text).hostname or "").removeprefix("www.")
            if host in {"skills.sh", "clawhub.ai"}:
                label = _UNSEARCHED_REGISTRIES[SkillsShSource.SOURCE_ID if host == "skills.sh" else ClawHubSource.SOURCE_ID][0]
        else:
            label = unsearched_registry(registry_from_identifier(text))
    return f"Hermes no longer sources skills from {label}. Existing installed copies are left unchanged." if label else ""


def short_name_refusal(meta: SkillMeta) -> str:
    """Why a short name may not resolve to ``meta``; ``""`` when it may."""
    return unsearched_source_notice(meta.source or "")


def unsearched_short_name_refusal(query: str, sources: list[SkillSource]) -> str:
    """Notice when a short name exactly matches only a cached excluded-registry row."""
    needle = query.strip().strip("/").lower()
    if not needle:
        return ""
    for source in sources:
        if source.source_id() != "hermes-index":
            continue
        for row in source.search(query, limit=20):
            names = {str(row.name).strip().lower(), str(row.identifier).rstrip("/").rsplit("/", 1)[-1].lower()}
            if needle in names and (notice := short_name_refusal(row)):
                return notice
    return ""


def searched_sources(sources: list[SkillSource]) -> list[SkillSource]:
    return [src for src in sources if not unsearched_registry(src.source_id())]


def _registry_prefixes() -> tuple[tuple[str, str], ...]:
    """Identifier prefixes each adapter accepts, from the adapters themselves (``<SOURCE_ID>/``, the
    skills.sh spellings, ``well-known:``), so a fetch no adapter answered still names the registry
    it was meant for. Bare owner/repo/path stays unresolved, ``github/<repo>/<skill>`` included:
    ``github`` is a GitHub account there."""
    return (
        *((f"{cls.SOURCE_ID}/", cls.SOURCE_ID) for cls in (OptionalSkillSource, ClawHubSource, LobeHubSource, BrowseShSource)),
        *((prefix, SkillsShSource.SOURCE_ID) for prefix in SkillsShSource._ID_PREFIX_ALIASES),
        (f"{WellKnownSkillSource.SOURCE_ID}:", WellKnownSkillSource.SOURCE_ID),
        ("http://", UrlSource.SOURCE_ID), ("https://", UrlSource.SOURCE_ID),
    )


def registry_from_identifier(identifier: str) -> str:
    """Id of the source ``identifier`` names by its prefix or by being a web address, else ``"unresolved"``."""
    lowered = identifier.lower()
    if lowered.startswith(("http://", "https://")) and "/.well-known/skills/" in lowered:
        return "well-known"
    return next((sid for prefix, sid in _registry_prefixes() if lowered.startswith(prefix)), "unresolved")


def _trimmed(identifier: str) -> str:
    return identifier.strip("/ \t\r\n")


def is_short_name(identifier: str) -> bool:
    """``my-skill``, also written ``my-skill/`` or ``/my-skill``: a stray slash adds no owner or source."""
    return "/" not in _trimmed(identifier)


def lookup_sources(sources: list[SkillSource], identifier: str) -> list[SkillSource]:
    """Adapters that may inspect or fetch ``identifier`` as the user gave it. A short name is a search,
    so it never reaches an unsearched registry through that adapter's own lookup, and an identifier
    that names its source reaches no unsearched registry but that one."""
    if is_short_name(identifier):
        return searched_sources(sources)
    if source_refusal_notice(identifier):
        return []
    named = registry_from_identifier(_trimmed(identifier))
    if named == "unresolved" or (named == LobeHubSource.SOURCE_ID and _trimmed(identifier).count("/") > 1):
        return searched_sources(sources)
    return [src for src in sources if src.source_id() == named and not unsearched_registry(src.source_id())]


def _probe_adapter(fn, identifier: str):
    """An adapter can fail independently, but deadline expiry stops the whole lookup."""
    skills_hub_http.lookup_timeout()
    try:
        result = fn(identifier)
    except (DeadlineExpired, SkillRevoked):
        raise
    except Exception:
        logger.debug("Skills Hub adapter probe failed", exc_info=True)
        result = None
    skills_hub_http.lookup_timeout()
    return result


def probe_sources(identifier: str, sources: list[SkillSource]):
    """(meta, bundle, source) from ONE adapter — mixing skills.sh metadata with a ClawHub zip of
    a same-named skill once showed the wrong SKILL.md. Falls back to the first meta-only hit.
    """
    first_meta = None
    first_meta_source = None
    for src in sources:
        meta = _probe_adapter(src.inspect, identifier)
        bundle = _probe_adapter(src.fetch, identifier)
        if bundle:
            if meta is None:
                meta = _probe_adapter(src.inspect, identifier)
            return meta, bundle, src
        if first_meta is None and meta:
            first_meta, first_meta_source = meta, src
    return first_meta, None, first_meta_source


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
        if provider_filter:
            results = _filter_results_by_provider(results, provider_filter)
        # Cached indexes may predate registry removal.
        return [r for r in results if not unsearched_registry(r.source or "")]
    except Exception as e:
        logger.debug("Search failed for %s: %s", src.source_id(), e)
        return []


_SourceBatch = list[tuple[int, SkillSource]]


def _select_active_sources(
    sources: list[SkillSource], source_filter: str,
) -> tuple[_SourceBatch, _SourceBatch]:
    """Split immediately searchable sources from registries covered by the index, without I/O."""
    if unsearched_registry(source_filter):
        return [], []
    ordered = list(enumerate(sources))
    if source_filter != "all" and not _provider_filter_of(source_filter):
        return [(i, src) for i, src in ordered if src.source_id() in (source_filter, "official")], []
    if not any(src.source_id() == "hermes-index" for src in sources):
        return ordered, []
    active = [(i, src) for i, src in ordered if src.source_id() not in API_SOURCE_IDS]
    deferred = [(i, src) for i, src in ordered if src.source_id() in API_SOURCE_IDS]
    return active, deferred


def _fan_out(
    active: _SourceBatch, deferred: _SourceBatch, query: str,
    per_source_limits: dict[str, int], provider_filter: str, deadline: float,
    on_source_done: Optional[Any], all_results: list[SkillMeta], source_counts: dict[str, int],
    timed_out_ids: list[str],
) -> _SourceBatch:
    """Collect results until the deadline and return registries eligible for an index-miss retry."""
    if not active or time.monotonic() >= deadline:
        timed_out_ids.extend(src.source_id() for _, src in active)
        return []
    # A context manager would join slow workers at shutdown and defeat the deadline.
    pool = DaemonThreadPoolExecutor(max_workers=min(len(active) + len(deferred), 8))
    pending = {}
    # A deferred registry retains its configured priority on an unavailable index.
    # Progress still follows completion order.
    batches: dict[int, list[SkillMeta]] = {}

    def submit(batch: _SourceBatch) -> None:
        for position, src in batch:
            sid = src.source_id()
            limit = per_source_limits.get(sid, 50)
            future = pool.submit(_search_one_source, src, query, limit, provider_filter)
            pending[future] = (sid, position)

    try:
        submit(active)
        while pending:
            done, _ = wait(pending, timeout=deadline - time.monotonic(), return_when=FIRST_COMPLETED)
            if not done:
                late = [sid for sid, _ in pending.values()]
                timed_out_ids.extend(late)
                logger.debug("Skills browse timed out waiting for: %s", ", ".join(late))
                break
            for future in done:
                sid, position = pending.pop(future)
                results = future.result()
                if results is None:
                    # Offline or invalid index: start the full registry search
                    # now, even if an independent source is still running.
                    if sid == "hermes-index" and time.monotonic() < deadline:
                        submit(deferred)
                        deferred = []
                    results = []
                source_counts[sid] = len(results)
                batches[position] = results
                if on_source_done:
                    with suppress(Exception):
                        on_source_done(sid, len(results))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    for position in sorted(batches):
        all_results.extend(batches[position])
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
    nothing for a non-empty query, those registries (never the unsearched
    ones) are queried within the same ``overall_timeout`` — capped at ``_INDEX_MISS_FALLBACK_BUDGET`` so a
    slow registry cannot turn an instant index miss into a 30 s stall — so
    every caller (CLI, TUI gateway, dashboard) still finds skills the index
    has not picked up yet.
    """
    deadline = time.monotonic() + skills_hub_http.lookup_timeout(overall_timeout)
    per_source_limits = per_source_limits or {}
    sources = searched_sources(sources)  # once, for both passes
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
        fallback = [(i, src) for i, src in skipped if src.source_id() in _INDEX_MISS_FALLBACK_IDS]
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
