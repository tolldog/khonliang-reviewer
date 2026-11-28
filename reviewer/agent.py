"""Reviewer as a bus agent.

Skills live here. Providers + selection policy live in sibling modules:

- ``reviewer.providers`` — concrete :class:`ReviewProvider`
  implementations (Ollama, Claude-via-CLI).
- ``reviewer.selector`` — resolves ``(backend, model)`` to a provider
  instance. Currently a stubbed selector (caller override + config
  default); rule-table-driven selection wires in once WU4 (rule table)
  lands on main.

Usage::

    # Install into the bus
    python -m reviewer.agent install --id reviewer-primary --bus http://localhost:8787 --config config.yaml

    # Start (normally done by the bus on boot)
    python -m reviewer.agent --id reviewer-primary --bus http://localhost:8787 --config config.yaml

    # Uninstall
    python -m reviewer.agent uninstall --id reviewer-primary --bus http://localhost:8787
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import json
import logging
import re
import sys
import time
import typing
import uuid
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from khonliang_bus import BaseAgent, Skill, Welcome, WelcomeEntryPoint, handler
from dataclasses import replace as dataclass_replace

from khonliang_reviewer import (
    SEVERITY_ORDER,
    ReviewFinding,
    ReviewRequest,
    ReviewResult,
    ReviewProvider,
    UsageEvent,
    Verdict,
    severity_rank,
)
from khonliang_reviewer.review_integrity import IndependencePolicy, load_policy

if typing.TYPE_CHECKING:
    from khonliang_bus.store_client import ArtifactHoldSpec, ArtifactMetadata, StoreClient, StoreError

from reviewer.distill import run_pipeline
from reviewer.rules.distill import Audience, BodyMode, DedupStrategy

from reviewer.config.prompts import (
    RepoPrompts,
    load_repo_prompts,
)
from reviewer.config.repo import (
    RepoConfig,
    RepoConfigUnreachableError,
    _assert_base_sha_reachable,
    _git_show_text,
    load as load_repo_config,
    provider_to_vendor,
)
from dispatcher_lib import DispatcherClient

from reviewer.github_client import GithubClientError, ReviewerGithubClient
from reviewer.receipt_evidence import PRReviewEvidence, authorship, candidate_model
from reviewer.providers import (
    ClaudeCliProvider,
    ClaudeCliProviderConfig,
    CodexCliProvider,
    CodexCliProviderConfig,
    DispatcherProvider,
    DispatcherProviderConfig,
    GhCopilotProvider,
    GhCopilotProviderConfig,
    OllamaProvider,
    OllamaProviderConfig,
    TabbyAPIProvider,
    TabbyAPIProviderConfig,
)
from reviewer.providers._prompt import (
    _METADATA_BINARY_QUESTIONS_KEY,
    BINARY_QUESTION_DIMENSIONS,
    validate_verdict_coverage,
)
from reviewer.pricing_seed import load_default_pricing
from reviewer.registry import ProviderRegistry
from reviewer.rules import PolicyInput, decide_distill, evaluate
from reviewer.selector import (
    DEFAULT_REVIEWER_BACKEND,
    DEFAULT_REVIEWER_MODEL,
    ProviderSelector,
    SelectorConfig,
    UnknownBackendError,
)
from reviewer.staging import (
    StagingHandleError,
    StagingNotImplemented,
    resolve as resolve_staging_handle,
)
from reviewer.storage import UsageStore, open_usage_store


logger = logging.getLogger(__name__)


_REQUEST_ID_PREFIX = "rev-"


def _generate_request_id() -> str:
    return f"{_REQUEST_ID_PREFIX}{uuid.uuid4().hex[:16]}"


def _as_dict(val: Any) -> dict[str, Any]:
    """Return ``val`` as a dict, or an empty dict when it isn't one."""
    return val if isinstance(val, dict) else {}


_SEVERITY_LABELS = {
    "nit": "🟢 Nit",
    "comment": "🟡 Comment",
    "concern": "🔴 Concern",
}


#: GitHub-supported values for the ``event`` parameter on a review
#: submission the reviewer agent is allowed to use. ``APPROVE`` is
#: deliberately excluded: FR fr_developer_e72d8835 pins approval
#: authority to humans. If a future FR ever grants machine approval,
#: it should add the value here behind an explicit opt-in flag rather
#: than being broadly accepted on the ``event`` arg.
_VALID_REVIEW_EVENTS = frozenset({"COMMENT", "REQUEST_CHANGES", "PENDING"})


#: Built-in default severity floor. ``"nit"`` means "keep everything" —
#: noise reduction is strictly opt-in so adding severity_floor to the
#: agent can't silently change the review output of repos that haven't
#: configured it. Matches the FR's precedence tail.
_DEFAULT_SEVERITY_FLOOR = "nit"


#: In-process-only passthrough keys on :attr:`ReviewRequest.metadata`.
#:
#: ``_khonliang_repo_prompts`` carries a :class:`RepoPrompts` snapshot
#: into providers so they can merge repo-side calibration material into
#: the LLM prompt. ``_khonliang_example_format`` carries the active
#: model config's ``example_format`` string (``xml`` | ``json`` |
#: ``markdown``) so the wrapping layer knows which vendor framing to
#: use for example blocks.
#:
#: Underscore-prefixed convention signals to anything reading metadata
#: naively (GitHub logs, serializers, bus event consumers) that these
#: keys are implementation detail — skip them if you don't know what
#: they mean. The usage event construction in both providers reads
#: specific named fields (``repo``, ``pr_number``), not the whole
#: metadata dict, so these non-JSON-serializable values never leave
#: the in-process path.
_METADATA_REPO_PROMPTS_KEY = "_khonliang_repo_prompts"
_METADATA_EXAMPLE_FORMAT_KEY = "_khonliang_example_format"
#: Region-sweep mode passthrough (fr_khonliang-reviewer_8fb20f1f). The
#: ``region_sweep`` skill arg is threaded to the prompt assembler via this
#: reserved in-process metadata key so both providers reach
#: :func:`build_review_prompt` with the same flag without changing the
#: ReviewRequest dataclass shape.
_METADATA_REGION_SWEEP_KEY = "_khonliang_region_sweep"
#: Binary-questions scoring-mode passthrough (fr_khonliang-reviewer_a585ea3d):
#: ``_METADATA_BINARY_QUESTIONS_KEY``, canonically defined in
#: ``reviewer.providers._prompt`` (imported at the top of this module) —
#: the providers gate verdict-coverage enforcement on the same key via
#: ``binary_questions_active``, so the agent and providers can't drift.

#: Reserved prefix for internal-only passthrough keys on
#: :attr:`ReviewRequest.metadata`. Every key carrying values the agent
#: itself injects (see ``_METADATA_*`` constants above) starts with this
#: prefix. Callers MUST NOT supply keys with this prefix via
#: ``args["metadata"]`` — :func:`_strip_reserved_metadata` scrubs any
#: that slip in before the caller dict is merged into the request. The
#: scrub is the single, authoritative defense: downstream providers and
#: prompt-assembly code can then trust that when a reserved key is
#: present the agent put it there, and can use the expected type
#: without redundant ``isinstance`` checks on a trust boundary the
#: agent already enforces.
_RESERVED_METADATA_PREFIX = "_khonliang_"


def _strip_reserved_metadata(user_metadata: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``user_metadata`` with reserved keys removed.

    Keys starting with :data:`_RESERVED_METADATA_PREFIX` are reserved
    for internal agent-side passthrough (repo-prompts snapshots,
    example-format hints). Accepting them from caller-supplied metadata
    would let an untrusted caller inject values into prompt-assembly
    code paths that expect specific in-process Python types — e.g.
    a :class:`RepoPrompts` instance the agent just built from a git-
    show read. Stripping before merge keeps the boundary simple: by
    the time the request reaches a provider, any reserved key it sees
    was put there by the agent itself.
    """
    if not user_metadata:
        return {}
    return {
        key: value
        for key, value in user_metadata.items()
        if not (isinstance(key, str) and key.startswith(_RESERVED_METADATA_PREFIX))
    }


class SeverityFloorError(ValueError):
    """Raised when a caller-supplied ``severity_floor`` isn't a known value.

    Subclass of :class:`ValueError` so existing ``except ValueError``
    blocks catch it, but distinct enough that callers wanting to branch
    on "validation error vs. other ValueError" can key on the class.
    """


def _validate_severity_floor(value: str, *, source: str) -> str:
    """Validate ``value`` is a known severity string; return it unchanged.

    Empty string is rejected by the caller (it's the "not set" sentinel
    at the skill-arg layer; callers resolve precedence before calling
    here). Unknown values raise :class:`SeverityFloorError` with a
    message naming ``source`` so operators can tell whether a skill
    arg or a config file is to blame.
    """
    if value not in SEVERITY_ORDER:
        raise SeverityFloorError(
            f"{source}: severity_floor={value!r} is not valid; "
            f"expected one of {list(SEVERITY_ORDER)}"
        )
    return value


class AudienceError(ValueError):
    """Raised when caller-supplied ``audience`` isn't a known value.

    The skill-arg layer accepts the empty string as a sentinel
    meaning "use the agent_consumption default"; non-empty values
    must be one of :data:`reviewer.rules.distill.Audience`'s
    Literal members or this error fires and the handler returns
    a structured error response.
    """


_VALID_AUDIENCES: frozenset[str] = frozenset(typing.get_args(Audience))
_DEFAULT_AUDIENCE: Audience = "agent_consumption"


def _resolve_audience(value: Any) -> Audience:
    """Resolve the caller's ``audience`` arg to a validated literal.

    Empty / non-string / unset values fall back to
    ``agent_consumption`` — the safe default the rule table also
    emits when no audience-specific row matches. Non-empty strings
    that don't match a known audience raise :class:`AudienceError`.
    """
    if not isinstance(value, str) or not value:
        return _DEFAULT_AUDIENCE
    if value not in _VALID_AUDIENCES:
        raise AudienceError(
            f"audience={value!r} is not valid; expected one of "
            f"{sorted(_VALID_AUDIENCES)}"
        )
    return value  # type: ignore[return-value]


class ScoringModeError(ValueError):
    """Raised when caller-supplied ``scoring_mode`` isn't a known value.

    The skill-arg layer accepts the empty string / unset as the
    ``holistic`` default; any non-empty value must be one of
    :data:`_VALID_SCORING_MODES` or this error fires and the handler
    returns a structured error response.
    """


#: Supported ``scoring_mode`` skill-arg values (fr_khonliang-reviewer_a585ea3d).
#: ``holistic`` = the pre-FR single-summary+findings review; ``binary_questions``
#: = BinEval-style decomposition into per-dimension yes/no verdicts (a
#: ``verdicts`` array on the result, scoped to ``pr_diff`` in prompt assembly).
_VALID_SCORING_MODES: frozenset[str] = frozenset({"holistic", "binary_questions"})
_DEFAULT_SCORING_MODE = "holistic"


def _resolve_scoring_mode(value: Any) -> str:
    """Resolve the caller's ``scoring_mode`` arg to a validated value.

    Empty / non-string / unset → ``holistic`` (the safe default that keeps
    the review byte-identical to the pre-FR path). Non-empty strings that
    don't match a known mode raise :class:`ScoringModeError`.
    """
    if not isinstance(value, str) or not value:
        return _DEFAULT_SCORING_MODE
    if value not in _VALID_SCORING_MODES:
        raise ScoringModeError(
            f"scoring_mode={value!r} is not valid; expected one of "
            f"{sorted(_VALID_SCORING_MODES)}"
        )
    return value


class ArtifactKindError(ValueError):
    """Raised when ``review_artifact``'s ``kind`` isn't a valid artifact type.

    Subclass of :class:`ValueError`; the handler maps it to a structured
    error response so the caller can fix the bad arg.
    """


#: Planning-artifact review kinds accepted by ``review_artifact``. Kept in
#: sync with ``reviewer.providers._prompt._ARTIFACT_KINDS`` and the
#: ``_artifact_design_kind`` / ``_docs_kind`` predicates in the rule table.
_VALID_ARTIFACT_KINDS: frozenset[str] = frozenset({"fr", "spec", "milestone"})


def _resolve_artifact_kind(value: Any) -> str:
    """Validate ``review_artifact``'s required ``kind`` arg.

    Unlike ``audience`` there is no safe default — an artifact review with
    no kind can't pick a rubric or provider, so an empty / unknown value
    raises :class:`ArtifactKindError`.
    """
    if not isinstance(value, str) or not value.strip():
        raise ArtifactKindError(
            "kind is required and must be one of "
            f"{sorted(_VALID_ARTIFACT_KINDS)}"
        )
    kind = value.strip()
    if kind not in _VALID_ARTIFACT_KINDS:
        raise ArtifactKindError(
            f"kind={kind!r} is not a valid artifact kind; expected one of "
            f"{sorted(_VALID_ARTIFACT_KINDS)}"
        )
    return kind


def _unwrap(envelope: Any) -> Any:
    """Pull the inner payload from a bus request envelope.

    ``self.request`` wraps a handler's result as ``{"result": <payload>}``;
    error/transport envelopes arrive flat. Return the inner ``result`` when
    present, otherwise the envelope itself, so store callers see one shape.
    """
    if isinstance(envelope, dict):
        return envelope.get("result", envelope)
    return envelope


def _resolve_artifact_content(args: dict[str, Any]) -> tuple[str | None, dict | None]:
    """Resolve a ``content`` / ``path`` artifact body.

    Precondition: the handler has already established that exactly one of
    ``content`` / ``path`` is the chosen source (``artifact_id`` ingestion is
    async and handled in the handler via the store). Accepts raw ``content``
    or a repo ``path`` resolved from ``base_sha`` via ``git show`` — same
    base-branch trust boundary as the ``.reviewer/`` loaders. Returns
    ``(content, None)`` on success or ``(None, error)`` on failure.
    """
    content = args.get("content")
    if isinstance(content, str) and content.strip():
        return content, None
    # Otherwise the chosen source is ``path``.
    path = str(args.get("path") or "").strip()
    repo_root = str(args.get("repo_root") or "").strip()
    base_sha = str(args.get("base_sha") or "").strip()
    if not repo_root or not base_sha:
        return None, {"error": "`path` ingestion requires `repo_root` and `base_sha`"}
    # Probe reachability first so a shallow clone / unreachable base_sha
    # surfaces a targeted fetch-depth hint instead of being mistaken for a
    # missing file (same gating as the .reviewer/ loaders).
    try:
        _assert_base_sha_reachable(Path(repo_root), base_sha, git_binary="git")
    except RepoConfigUnreachableError as exc:
        return None, {"error": str(exc), "error_category": "base_sha_unreachable"}
    text = _git_show_text(Path(repo_root), base_sha, path, git_binary="git")
    if text is None or not text.strip():
        return None, {
            "error": f"artifact path {path!r} not found at base_sha {base_sha!r}"
        }
    return text, None


#: Legacy bus-mode window. Store mode assembles and verifies every page.
_ARTIFACT_GET_MAX_CHARS = 200_000

#: Store artifact ``kind`` under which review_artifact results are persisted
#: (write in :meth:`_persist_review`, read in ``list_reviews``).
_REVIEW_ARTIFACT_KIND = "reviewer_artifact_review"

#: Store artifact ``kind`` under which cross-model verdict-disagreement
#: records are persisted (fr_khonliang-reviewer_a585ea3d PR C). One artifact
#: per ``verdict_probe`` run; written in :meth:`_run_verdict_probe`. Storage
#: only in this FR — the prompt-rule tuning loop that consumes these is a
#: follow-up FR.
_VERDICT_DISAGREEMENT_KIND = "reviewer_verdict_disagreement"

_STORE_READ_PAGE_CHARS = 20_000
_REVIEW_HOLD_PURPOSE = "review-history"
_DISAGREEMENT_HOLD_PURPOSE = "verdict-disagreement"


class _ArtifactReadIncomplete(Exception):
    """Store's pages could not be verified as the complete artifact."""


def _store_error(operation: str, exc: StoreError) -> dict[str, str]:
    return {"error": f"{operation}: {exc}", "error_category": f"store_{exc.code}"}


def _parse_created_at(created_at: Any) -> float | None:
    """Epoch seconds for the store's ISO-8601 ``created_at``, or ``None``.

    Handles ``"2026-06-07 22:08:11"`` and the ``T``-separator form. ``None``
    on missing / unparseable input so callers decide how to treat it.
    """
    if not isinstance(created_at, str) or not created_at.strip():
        return None
    try:
        return datetime.fromisoformat(created_at.strip()).timestamp()
    except ValueError:
        return None


#: PR files that ``review_pr`` routes to the artifact-review pipeline: markdown
#: planning docs under ``specs/`` (e.g. ``specs/MS-B/spec.md``). Code files keep
#: the diff pipeline; per-file splitting of *mixed* PRs is a follow-on
#: (fr_reviewer_19c871ab B4).
_ARTIFACT_PR_FILE_RE = re.compile(r"(?:^|/)specs/.+\.md$")


def _is_artifact_pr_file(path: str) -> bool:
    return bool(_ARTIFACT_PR_FILE_RE.search(path.strip()))


def _diff_changed_paths(diff: str) -> list[str]:
    """Target paths from a unified diff's ``diff --git a/x b/<path>`` headers."""
    paths: list[str] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            marker = line.split(" b/", 1)
            if len(marker) == 2 and marker[1].strip():
                paths.append(marker[1].strip())
    return paths


#: khonliang FR id shape: ``fr_<repo>_<hex>`` (e.g. ``fr_reviewer_19c871ab``,
#: ``fr_store_8e5cae37``, ``fr_khonliang-researcher_f50567f8``). The repo segment
#: allows lowercase letters, digits, and hyphens; the trailing segment is a hex
#: suffix of 6+ chars. Matched case-insensitively in free-text spec bodies.
_FR_ID_RE = re.compile(r"\bfr_[a-z0-9-]+_[0-9a-f]{6,}\b", re.IGNORECASE)

#: SequenceMatcher ratio above which two same-repo FR ids' **hex suffixes** are
#: treated as a near-miss (likely typo) rather than two distinct FRs. Only the
#: suffix is compared (after requiring an identical ``fr_<repo>`` segment), so
#: repo-name length can't inflate the score — a long repo name otherwise pushes
#: unrelated suffixes over the bar on whole-id matching. A 1-char diff in a 6–8
#: char hex suffix ratios ~0.83–0.88 (clears); a 2-char diff ~0.67–0.75 (does
#: not). Tuned to catch single-char fat-fingers without flagging distinct FRs.
_DRIFT_SUFFIX_CUTOFF = 0.8


def _extract_fr_ids(text: str) -> list[str]:
    """Order-preserving, deduped, lowercased FR ids mentioned in free text."""
    seen: dict[str, None] = {}
    for match in _FR_ID_RE.finditer(text or ""):
        seen.setdefault(match.group(0).lower(), None)
    return list(seen)


def _split_fr_id(fr_id: str) -> tuple[str, str]:
    """``fr_<repo>_<hex>`` → ``("fr_<repo>", "<hex>")`` (split on the last ``_``)."""
    prefix, _, suffix = fr_id.rpartition("_")
    return prefix, suffix


def _near_fr_id(fr_id: str, candidates: list[str]) -> str | None:
    """Closest *same-repo* candidate whose hex suffix is a near-miss, or ``None``.

    Only candidates sharing the exact ``fr_<repo>`` segment are eligible, and only
    the hex suffix is fuzzy-compared (:data:`_DRIFT_SUFFIX_CUTOFF`) — so a typo is
    a single mistyped hex char, not an artifact of repo-name length.
    """
    prefix, suffix = _split_fr_id(fr_id)
    # suffix -> full id, restricted to same-repo candidates (excluding self).
    same_repo: dict[str, str] = {}
    for cand in candidates:
        cand_prefix, cand_suffix = _split_fr_id(cand)
        if cand_prefix == prefix and cand != fr_id:
            same_repo.setdefault(cand_suffix, cand)
    if not same_repo:
        return None
    near = difflib.get_close_matches(
        suffix, list(same_repo), n=1, cutoff=_DRIFT_SUFFIX_CUTOFF
    )
    return same_repo[near[0]] if near else None


def _spec_milestone_drift_findings(
    spec_body: str, cluster: list[str]
) -> list[dict[str, Any]]:
    """Fuzzy spec↔milestone FR-cluster drift findings (pure comparison).

    Compares the FR ids a spec body actually *mentions* against the milestone's
    ``fr_ids`` cluster (fetched by the caller) and surfaces structural drift the
    LLM rubric can't see reliably:

    - **typo** (``concern``): a mentioned id that is not in the cluster but is a
      same-repo near-miss of a cluster id (:func:`_near_fr_id`) — a likely wrong id.
    - **extra** (``comment``): a mentioned id that is neither in the cluster nor a
      near-miss of any cluster id — the spec references work outside the milestone
      (often intentional, so only informational).
    - **omission** (``concern``): a cluster FR the spec never mentions and that no
      mentioned typo points at — the spec has drifted from the milestone it was
      drafted from (or the cluster grew).

    Typos are detected from the spec side against the *whole* cluster (so a typo
    is caught even when the correct id is also present), and the cluster id a typo
    explains is not double-reported as an omission. ``§Milestone``-anchored;
    ``cluster`` empty → ``[]``.
    """
    if not cluster:
        return []
    # Order-preserving dedup + lowercase so comparisons are case-insensitive.
    cluster_norm = list(
        dict.fromkeys(c.lower() for c in cluster if isinstance(c, str) and c.strip())
    )
    if not cluster_norm:
        return []
    mentioned = _extract_fr_ids(spec_body)
    cluster_set = set(cluster_norm)

    findings: list[dict[str, Any]] = []
    typo_targets: set[str] = set()  # cluster ids explained by a mentioned typo
    for fr in mentioned:
        if fr in cluster_set:
            continue
        near = _near_fr_id(fr, cluster_norm)
        if near is not None:
            typo_targets.add(near)
            findings.append(
                {
                    "severity": "concern",
                    "title": f"Possible FR id typo for {near}",
                    "body": (
                        f"The milestone cluster includes {near!r}, but the spec "
                        f"mentions {fr!r} (same repo, near-miss suffix). Likely a "
                        "typo — reconcile the id."
                    ),
                    "category": "spec-milestone-drift",
                    "path": None,
                    "line": None,
                    "section": "§Milestone",
                    "suggestion": f"Use {near!r} to match the milestone cluster.",
                }
            )
        else:
            findings.append(
                {
                    "severity": "comment",
                    "title": f"Spec references FR {fr} outside the milestone",
                    "body": (
                        f"The spec mentions {fr!r}, which is not in the milestone's FR "
                        "cluster. If the spec's scope intentionally exceeds the "
                        "milestone this is fine; otherwise the cluster may be stale."
                    ),
                    "category": "spec-milestone-drift",
                    "path": None,
                    "line": None,
                    "section": "§Milestone",
                    "suggestion": None,
                }
            )

    mentioned_set = set(mentioned)
    for fr in cluster_norm:
        if fr in mentioned_set or fr in typo_targets:
            continue
        findings.append(
            {
                "severity": "concern",
                "title": f"Spec omits milestone FR {fr}",
                "body": (
                    f"{fr!r} is in the milestone's FR cluster but is not "
                    "mentioned in the spec — the spec has drifted from the "
                    "milestone (stale spec, or the cluster changed)."
                ),
                "category": "spec-milestone-drift",
                "path": None,
                "line": None,
                "section": "§Milestone",
                "suggestion": None,
            }
        )
    return findings


def _split_diff_excluding(diff: str, exclude_paths: set[str]) -> str:
    """Return the unified diff with the excluded files' sections removed.

    Splits on ``diff --git `` boundaries and drops any section whose b-side
    path is in ``exclude_paths``; the remaining sections are rejoined
    byte-intact. Used by review_pr's mixed-PR routing to build a code-only diff
    (spec files go to the artifact pipeline instead).
    """
    if not exclude_paths:
        return diff
    out: list[str] = []
    keep = True
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            marker = line.split(" b/", 1)
            path = marker[1].strip() if len(marker) == 2 else ""
            keep = path not in exclude_paths
        if keep:
            out.append(line)
    return "".join(out)


def _merge_review_results(*results: dict[str, Any]) -> dict[str, Any]:
    """Combine several review_result dicts (summaries + findings) into one.

    Used when review_pr reviews a mixed PR through two pipelines (diff +
    artifact) and posts a single aggregated GitHub review.
    """
    summaries = [
        s for r in results if (s := str(r.get("summary") or "").strip())
    ]
    findings: list[dict[str, Any]] = []
    for r in results:
        fs = r.get("findings")
        if isinstance(fs, list):
            findings.extend(fs)
    failed = next((r for r in results if r.get("error")), None)
    merged: dict[str, Any] = {
        "summary": " | ".join(summaries) if summaries else "Review — no findings.",
        "findings": findings,
        "disposition": "errored" if failed else "posted",
        "error": failed["error"] if failed else "",
    }
    if failed:
        merged["error_category"] = failed.get("error_category", "")
    # Carry provider identity + usage from the first result that has it (the
    # primary code review in the mixed case) rather than hard-coding empties
    # or dropping it. ``verdicts`` rides the same rule: only the diff
    # pipeline produces them (binary_questions is pr_diff-scoped), so the
    # first — and only — verdicts-bearing part is the code review; without
    # this carry a mixed PR under scoring_mode='binary_questions' would
    # silently drop the verdicts the caller asked for
    # (fr_khonliang-reviewer_a585ea3d PR C).
    for key in ("backend", "model", "usage", "verdicts", "artifact_reviews"):
        for r in results:
            val = r.get(key)
            if val:
                merged[key] = val
                break
    return merged


class DistillOverrideError(ValueError):
    """Raised when a caller-supplied distill override (``body_mode`` /
    ``dedup`` / ``max_findings``) isn't a valid value.

    Subclass of :class:`ValueError`; the handler maps it to a structured
    error response so the caller can fix the bad arg.
    """


_VALID_BODY_MODES: frozenset[str] = frozenset(typing.get_args(BodyMode))
#: ``semantic`` is reserved (no transform implemented; ``apply_dedup``
#: raises on it), so the skill arg accepts only the implemented strategies
#: and rejects ``semantic`` up front rather than failing mid-pipeline.
_VALID_DEDUP_OVERRIDES: frozenset[str] = frozenset({"none", "exact", "title_substring"})


def _resolve_body_mode_override(value: Any) -> "BodyMode | None":
    """Caller's ``body_mode`` distill override, or ``None`` when unset.

    ``""`` / non-string = unset (the rule-table audience value applies).
    A non-empty unknown value raises :class:`DistillOverrideError`.
    """
    if not isinstance(value, str) or not value:
        return None
    if value not in _VALID_BODY_MODES:
        raise DistillOverrideError(
            f"body_mode={value!r} is not valid; expected one of "
            f"{sorted(_VALID_BODY_MODES)}"
        )
    return value  # type: ignore[return-value]


def _resolve_dedup_override(value: Any) -> "DedupStrategy | None":
    """Caller's ``dedup`` distill override, or ``None`` when unset.

    ``""`` / non-string = unset. ``"semantic"`` is rejected with a clear
    "reserved / not implemented" message; other unknowns also raise
    :class:`DistillOverrideError`.
    """
    if not isinstance(value, str) or not value:
        return None
    if value == "semantic":
        raise DistillOverrideError(
            "dedup='semantic' is reserved for a future embedding-similarity "
            "transform and is not implemented; use 'none', 'exact', or "
            "'title_substring'"
        )
    if value not in _VALID_DEDUP_OVERRIDES:
        raise DistillOverrideError(
            f"dedup={value!r} is not valid; expected one of "
            f"{sorted(_VALID_DEDUP_OVERRIDES)} (or unset)"
        )
    return value  # type: ignore[return-value]


def _resolve_max_findings_override(value: Any) -> int | None:
    """Caller's ``max_findings`` cap override, or ``None`` when unset.

    ``0`` / non-int = unset (no cap from the skill arg; the rule-table
    audience value applies). A positive int caps the count; a negative
    int raises :class:`DistillOverrideError`. ``bool`` is rejected as
    non-int (``True``/``False`` shouldn't land as 1/0).
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value == 0:
        return None
    if value < 0:
        raise DistillOverrideError(
            f"max_findings={value!r} is not valid; expected a positive "
            "integer (or 0/unset)"
        )
    return value


class ConsensusError(ValueError):
    """Raised when caller-supplied ``consensus_runs`` / ``consensus_min``
    fail validation.

    Subclass of :class:`ValueError` so existing ``except ValueError``
    blocks catch it, but distinct enough that callers wanting to branch
    on "validation error vs. other ValueError" can key on the class.
    """


class EvaluatorError(ValueError):
    """Raised when caller-supplied ``evaluator_hot`` spec fails validation.

    The skill-arg layer accepts ``"<backend>:<model>"`` strings.
    Empty string is the absence sentinel (no evaluator); non-empty
    values must parse cleanly and reference a registered backend, or
    they raise this error and the handler converts it to a structured
    error response.
    """


def _parse_evaluator_spec(spec: str) -> tuple[str, str]:
    """Parse ``"<backend>:<model>"`` into the pair.

    Both halves must be non-empty; the colon is the only separator
    (model strings rarely contain colons in this codebase, and the
    Ollama wire spec ``model:tag`` uses a different syntax in the
    tag namespace — model strings here are the *tag-included* form
    treated as opaque after the first colon). Validation errors raise
    :class:`EvaluatorError` with a message naming the offending value
    so callers can correct it.
    """
    head, _, tail = spec.partition(":")
    head = head.strip()
    tail = tail.strip()
    if not head or not tail:
        raise EvaluatorError(
            f"evaluator_hot={spec!r} must be of the form "
            f"'<backend>:<model>' with both halves non-empty "
            f"(after whitespace trimming)"
        )
    return head, tail


class VerdictProbeError(ValueError):
    """Raised when caller-supplied ``verdict_probe`` spec fails validation.

    Same contract shape as :class:`EvaluatorError`: empty string is the
    absence sentinel (no probe); non-empty values must parse cleanly and
    reference a registered backend, or the handler converts this into a
    structured error response before any provider call.
    """


def _parse_verdict_probe_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``"<backend>"`` or ``"<backend>:<model>"`` into the pair.

    The two-part form reuses :func:`_parse_evaluator_spec` (same separator
    semantics: first colon splits, the model half is opaque and may itself
    carry colons — Ollama ``model:tag``). The bare-backend form returns
    ``model=None`` so the selector's default-model resolution applies —
    unlike ``evaluator_hot``, a probe caller may reasonably say "whatever
    that backend's default is". Errors raise :class:`VerdictProbeError`
    naming the ``verdict_probe`` arg (not ``evaluator_hot``) so the caller
    can correct the right field.
    """
    if ":" not in spec:
        backend = spec.strip()
        if not backend:
            raise VerdictProbeError(
                f"verdict_probe={spec!r} must be '<backend>' or "
                f"'<backend>:<model>' with non-empty parts "
                f"(after whitespace trimming)"
            )
        return backend, None
    try:
        return _parse_evaluator_spec(spec)
    except EvaluatorError as exc:
        raise VerdictProbeError(
            f"verdict_probe={spec!r} must be '<backend>' or "
            f"'<backend>:<model>' with non-empty parts "
            f"(after whitespace trimming)"
        ) from exc


def _coerce_consensus_int(value: Any, *, default: int) -> int:
    """Return a positive int if ``value`` is one, else ``default``.

    The bus boundary delivers ints as JSON; the schema default is ``1``
    (effectively absent — single-pass review). Treat any non-int /
    non-positive payload as absent rather than crashing the handler;
    explicit out-of-range values still get rejected by
    :func:`_validate_consensus` so callers don't silently land in a
    weird state. Accepts ``int`` only (rejects ``bool`` because
    ``bool`` is an ``int`` subclass and ``consensus_runs=True`` would
    otherwise quietly become 1).
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int) and value > 0:
        return value
    return default


#: Hard cap on ``consensus_runs`` to keep a typo from spawning a
#: cluster of concurrent provider calls. 16 is generous — best-of-N
#: literature typically uses 3-7; the cb081fa8 FR's token-budget
#: calculation assumes N ≤ 5. Above 16 is almost certainly a mistake
#: or an abuse vector and the agent fails fast rather than overloading
#: the local Ollama (or burning subscription quota on Claude-CLI).
_CONSENSUS_RUNS_MAX = 16


def _validate_consensus(runs: int, min_count: int) -> None:
    """Cross-validate the consensus pair after coercion.

    ``runs >= 1`` and ``min_count >= 1`` are guaranteed by
    :func:`_coerce_consensus_int`. This function performs the
    cross-checks that don't fit in the per-field coercion:

    - ``runs <= _CONSENSUS_RUNS_MAX`` — typo / abuse guard against
      spawning a flood of concurrent calls.
    - ``min_count <= runs`` — catches caller bugs like
      ``consensus_runs=2, consensus_min=3`` where no finding could
      ever survive (and the trickier
      ``consensus_runs=1, consensus_min=2`` which would otherwise
      silently take the single-call fast path).

    Raises :class:`ConsensusError` with a message naming the
    offending pair so callers can act on the validation failure.
    """
    if runs > _CONSENSUS_RUNS_MAX:
        raise ConsensusError(
            f"consensus_runs={runs} exceeds max {_CONSENSUS_RUNS_MAX}; "
            f"refusing to spawn more concurrent provider calls"
        )
    if min_count > runs:
        raise ConsensusError(
            f"consensus_min={min_count} cannot exceed "
            f"consensus_runs={runs}; no finding could survive"
        )


def _consensus_finding_key(
    finding: ReviewFinding,
) -> tuple[str, str, int, str]:
    """Anchor key used to detect "same finding" across consensus runs.

    Inline findings (path **and** line both set) anchor on
    ``(severity, path, line, normalized_title)`` — the line gives the
    strongest signal that two findings refer to the same code site.
    Summary-level findings (path / line absent) anchor on
    ``(severity, "", 0, normalized_title)`` so the title carries the
    overlap detection alone.

    Findings with ``path`` set but ``line=None`` (or vice versa) are
    treated as summary-level — same as the both-absent case — so they
    consolidate with other summary-level findings sharing the same
    title rather than producing a third "weird" key shape that
    nothing else groups with. (Copilot R4 PR#37: the prior code
    used ``finding.path or ""`` and ``finding.line or 0`` independently,
    which silently created a partial-anchor key for the path-only /
    line-only case and contradicted the docstring.)

    Title normalization (lowercase + whitespace collapse) tolerates
    minor wording drift across runs without softening the
    "10×-outlier survives unchanged" property — a unique outlier
    still has a unique normalized title and is never grouped with an
    unrelated finding.
    """
    title_norm = " ".join(finding.title.lower().split())
    if finding.path and finding.line is not None:
        return (finding.severity, finding.path, finding.line, title_norm)
    return (finding.severity, "", 0, title_norm)


def _consolidate_consensus_results(
    results: list[ReviewResult],
    *,
    min_count: int,
    base_request_id: str,
) -> ReviewResult:
    """Merge N successful results into one via finding-overlap consolidation.

    Findings are grouped by :func:`_consensus_finding_key`; groups
    smaller than ``min_count`` are dropped. Surviving groups
    contribute their first-occurring finding verbatim — no body
    merging, no severity averaging. Picking the first occurrence (in
    run order) is deterministic and preserves the canonical bytes the
    model produced rather than synthesizing prose that no model wrote.

    Usage records are summed (tokens, cost) except for ``duration_ms``
    which takes the max (the runs are concurrent so wall-clock is the
    longest, not the sum). The returned result reports the base
    ``request_id`` and the first run's ``backend`` / ``model`` /
    ``disposition`` — they're identical across runs in the typical
    case (same provider, same model, same outcome).
    """
    groups: dict[tuple[str, str, int, str], list[ReviewFinding]] = {}
    insertion_order: list[tuple[str, str, int, str]] = []
    for result in results:
        for finding in result.findings:
            key = _consensus_finding_key(finding)
            if key not in groups:
                groups[key] = []
                insertion_order.append(key)
            groups[key].append(finding)

    surviving = [
        groups[key][0]
        for key in insertion_order
        if len(groups[key]) >= min_count
    ]

    base = results[0]
    summary = next((r.summary for r in results if r.summary), "")
    usage_events = [r.usage for r in results if r.usage is not None]
    usage = _merge_usage_events(usage_events, base_request_id) if usage_events else None

    return ReviewResult(
        request_id=base_request_id,
        summary=summary,
        findings=surviving,
        disposition=base.disposition,
        error="",
        error_category="",
        usage=usage,
        backend=base.backend,
        model=base.model,
    )


def _merge_usage_events(
    events: list[UsageEvent],
    base_request_id: str,
) -> UsageEvent:
    """Merge the available usage events for a consensus request.

    Caller guarantees ``events`` is non-empty, but the originating
    review runs need not all have succeeded or emitted usage. Two
    call sites exercise this helper:

    1. Success path (:func:`_consolidate_consensus_results`) — every
       run completed successfully and contributes a usage event.
    2. Error path (:meth:`ReviewerAgent._run_consensus`) — the
       first errored run is surfaced, but usage from runs that
       completed before the error is still merged so cost-accounting
       captures real spend. The error-path caller subsequently
       overrides ``disposition`` / ``error`` / ``error_category``
       from the failing run on the returned ``UsageEvent`` because
       this helper inherits those fields from the first event
       (typically a successful run).

    Token / cost fields sum across the provided usage events (true
    compute spend for the usage we observed); ``duration_ms`` is the
    max of the per-run durations (concurrent wall-clock, not serial).
    Identity fields (``backend``, ``model``, ``repo``, ``pr_number``,
    ``timestamp``, ``disposition``) take the first event's value —
    they're invariant across runs in the typical case, and the
    first-event pick keeps the trace anchored at the earliest start
    time.

    ``request_id`` is rewritten to ``base_request_id`` (sans the
    ``-rN`` per-run suffix) so the usage record is searchable under
    the same id the caller asked for.
    """
    base = events[0]
    return UsageEvent(
        timestamp=base.timestamp,
        backend=base.backend,
        model=base.model,
        input_tokens=sum(e.input_tokens for e in events),
        output_tokens=sum(e.output_tokens for e in events),
        cache_read_tokens=sum(e.cache_read_tokens for e in events),
        cache_creation_tokens=sum(e.cache_creation_tokens for e in events),
        duration_ms=max(e.duration_ms for e in events),
        disposition=base.disposition,
        request_id=base_request_id,
        repo=base.repo,
        pr_number=base.pr_number,
        estimated_api_cost_usd=sum(e.estimated_api_cost_usd for e in events),
        error="",
        error_category="",
        # Reset to 0 — the severity_floor pass that runs after
        # consensus will bump this on the merged result.
        findings_filtered_count=0,
    )


def _load_repo_prompts_from_context(
    context: dict[str, Any],
) -> RepoPrompts | None:
    """Best-effort load of ``.reviewer/prompts/`` from context hints.

    Symmetric with :func:`_resolve_repo_severity_floor`: activates only
    when the caller threads ``repo_root`` + ``base_sha`` through
    ``context``. Orchestrators without a local clone (``review_pr``
    today, which fetches via the GitHub API) skip this layer and the
    review falls back to the built-in prompt only.

    Returns ``None`` — not an empty :class:`RepoPrompts` — when the
    layer is not applicable. Infrastructure failures (shallow clone,
    git subsystem error) log at warning and collapse to ``None``; the
    reviewer still runs, just without the repo-side prompt additions.
    A hard failure here would defeat the point of the whole graceful-
    absence contract that the rest of the ``.reviewer/`` loader
    carries.
    """
    repo_root = context.get("repo_root")
    base_sha = context.get("base_sha")
    if not isinstance(repo_root, str) or not repo_root:
        return None
    if not isinstance(base_sha, str) or not base_sha:
        return None
    try:
        prompts: RepoPrompts = load_repo_prompts(repo_root, base_sha=base_sha)
    except RepoConfigUnreachableError as exc:
        logger.warning("repo prompts load skipped: %s", exc)
        return None
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("repo prompts load failed: %s", exc)
        return None
    if prompts.is_empty:
        # Normalise "tree present but empty" to "tree absent" so
        # downstream code has one signal for "nothing to merge" —
        # avoids branching on ``.is_empty`` at every call site.
        return None
    return prompts


def _load_repo_config_from_context(
    context: dict[str, Any],
) -> RepoConfig | None:
    """Best-effort load of ``.reviewer/config.yaml`` from context hints.

    Consolidates the git-plumbing + YAML-parse path that was previously
    duplicated inside :func:`_resolve_repo_severity_floor` and
    :func:`_resolve_example_format_from_config`. Callers that need the
    config for multiple resolutions (e.g. ``handle_review_text`` resolves
    both the severity floor and the model-config example_format) should
    invoke this helper once and thread the result into each resolver —
    otherwise every resolver re-runs ``git show`` and re-parses the YAML.

    Returns ``None`` when the context lacks ``repo_root`` / ``base_sha``
    hints, or when the config is unreachable / fails to load. The
    graceful-absence contract is preserved: a config-loader failure
    never fails the review.
    """
    repo_root = context.get("repo_root")
    base_sha = context.get("base_sha")
    if not isinstance(repo_root, str) or not repo_root:
        return None
    if not isinstance(base_sha, str) or not base_sha:
        return None
    try:
        return load_repo_config(repo_root, base_sha=base_sha)
    except RepoConfigUnreachableError as exc:
        logger.warning("repo config read skipped: %s", exc)
        return None
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("repo config read failed: %s", exc)
        return None


def _resolve_example_format_from_config(
    cfg: RepoConfig | None,
    *,
    kind: str,
    vendor: str,
    model: str,
) -> str | None:
    """Consult ``.reviewer/models/<vendor>/<model>.yaml`` for ``example_format``.

    Accepts a pre-loaded :class:`RepoConfig` (or ``None`` when the
    context didn't yield one) rather than re-loading from
    ``repo_root``/``base_sha`` — the caller is expected to have obtained
    the config via :func:`_load_repo_config_from_context` and pass it in
    so the underlying ``git show`` + YAML parse happens once per
    ``handle_review_text`` invocation.

    Returns the string value verbatim when present and a string; any
    other value (missing file, wrong type, empty) returns ``None`` so
    the caller falls through to the markdown default inside
    :func:`build_review_prompt`.
    """
    if cfg is None:
        return None
    resolved = cfg.resolve(kind=kind, vendor=vendor, model=model)
    value = resolved.get("example_format")
    if isinstance(value, str) and value:
        return value
    return None


def _resolve_num_ctx_from_config(
    cfg: RepoConfig | None,
    *,
    kind: str,
    vendor: str,
    model: str,
) -> int | None:
    """Consult ``.reviewer/models/<vendor>/<model>.yaml`` for ``num_ctx``.

    Closes MS-D's fr_reviewer_2c751c3b Acceptance #2, which shipped
    everything except this: the FR's own text names per-model
    ``.reviewer/models/ollama/<model>.yaml: num_ctx`` as a way to hold
    context-window size constant for measurement runs, but until now
    nothing ever read it — ``num_ctx`` resolution was only
    ``request.metadata`` (caller override) -> ``providers.ollama.num_ctx``
    (global operator config) -> the auto-bump heuristic. Same contract
    and precedence position as :func:`_resolve_example_format_from_config`
    (accepts a pre-loaded :class:`RepoConfig`, returns ``None`` on any
    absence/wrong-type case so the caller falls through to the next layer).
    """
    if cfg is None:
        return None
    resolved = cfg.resolve(kind=kind, vendor=vendor, model=model)
    value = resolved.get("num_ctx")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _resolve_repo_severity_floor(cfg: RepoConfig | None) -> str | None:
    """Best-effort read of ``review.severity_floor`` from ``.reviewer/config.yaml``.

    Accepts a pre-loaded :class:`RepoConfig` (or ``None``) rather than
    re-loading from context — the caller is expected to obtain the config
    once via :func:`_load_repo_config_from_context` and thread it into
    both this helper and
    :func:`_resolve_example_format_from_config`. This prevents the
    duplicate git-plumbing + YAML-parse that would otherwise fire per
    ``handle_review_text`` invocation.

    Returns ``None`` when the layer is not applicable (config absent /
    value unset). The skill-arg layer is still honored by the caller
    because it's resolved first.
    """
    if cfg is None:
        return None
    return cfg.severity_floor


def _format_for_github(
    review_result: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Translate a :class:`ReviewResult` dict into GitHub review shape.

    Returns ``(summary_body, inline_comments)``:

    - ``summary_body`` — top-level review body. Always carries the
      review summary; summary-level findings (those without
      ``path``/``line``) are appended as a short bullet list so they
      don't get lost.
    - ``inline_comments`` — list of GitHub inline-comment dicts
      ``{"path", "line", "side": "RIGHT", "body"}``, one per finding
      that carries ``path`` + ``line``. Body includes a severity
      label, the finding title, its body, and an optional
      ````suggestion```` block.
    """
    summary = str(review_result.get("summary") or "")
    findings = review_result.get("findings") or []
    if not isinstance(findings, list):
        findings = []

    inline_comments: list[dict[str, Any]] = []
    summary_extras: list[str] = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        title = str(finding.get("title") or "").strip()
        body_text = str(finding.get("body") or "").strip()
        severity = str(finding.get("severity") or "comment")
        label = _SEVERITY_LABELS.get(severity, severity)
        path = finding.get("path")
        line = finding.get("line")
        suggestion = finding.get("suggestion")

        # GitHub review-comments require a string path and a POSITIVE
        # line number; ``bool`` is excluded explicitly because it
        # subclasses ``int`` (``True`` would otherwise read as line 1).
        # Findings that don't satisfy both fall back to summary-level
        # notes to avoid 422 Unprocessable Entity from GitHub.
        anchored = (
            isinstance(path, str)
            and bool(path)
            and isinstance(line, int)
            and not isinstance(line, bool)
            and line > 0
        )
        if anchored:
            parts = [f"**{label} — {title}**" if title else f"**{label}**"]
            if body_text:
                parts.append(body_text)
            if isinstance(suggestion, str) and suggestion:
                parts.append(f"```suggestion\n{suggestion}\n```")
            inline_comments.append(
                {
                    "path": path,
                    "line": int(line),
                    "side": "RIGHT",
                    "body": "\n\n".join(parts),
                }
            )
        else:
            headline = f"- **{label}**"
            if title:
                headline += f" — {title}"
            if body_text:
                headline += f": {body_text}"
            summary_extras.append(headline)

    body = summary.strip()
    if summary_extras:
        # Always mark the extras with a heading so the bullet list has
        # a clear context, even when the model returned an empty
        # top-level summary.
        separator = "\n\n" if body else ""
        body += f"{separator}### Additional notes\n\n" + "\n".join(summary_extras)
    if not body:
        body = "No findings."
    return body, inline_comments


def _estimate_diff_size(content: str, kind: str) -> tuple[int, int]:
    """Rough (line_count, file_count) for rule-table input.

    Only non-zero for ``kind == "pr_diff"``. Cheap to compute and good
    enough for coarse-grained routing; callers with authoritative
    counts can pass them through ``context["diff_line_count"]`` /
    ``context["diff_file_count"]`` to override.
    """
    if kind != "pr_diff":
        return 0, 0
    line_count = content.count("\n")
    file_count = content.count("\ndiff --git")
    if content.startswith("diff --git"):
        file_count += 1
    return line_count, file_count


def _resolve_payload_arg(args: dict[str, Any], *, prefer: str = "content") -> str:
    """Resolve the review payload from either ``content`` or ``diff``.

    Both ``review_text`` and ``review_diff`` skills accept either arg
    name so subagents can call whichever feels natural — the two
    skills differ in framing (freeform text vs unified-diff bytes),
    not in field name. Resolution rules:

    - The ``prefer``-named arg wins when it's a non-empty string.
    - The other arg is consulted when the preferred one is missing,
      empty, or non-string.
    - Returns ``""`` when neither carries a non-empty string (the
      caller surfaces "required" as an error).

    The ``prefer`` parameter lets each skill's handler keep its
    canonical name authoritative on ties: review_text prefers
    ``content``, review_diff prefers ``diff``.
    """
    primary = args.get(prefer)
    if isinstance(primary, str) and primary:
        return primary
    other_name = "diff" if prefer == "content" else "content"
    secondary = args.get(other_name)
    if isinstance(secondary, str) and secondary:
        return secondary
    return ""


def _resolve_payload_or_staging(
    args: dict[str, Any], *, prefer: str = "content"
) -> tuple[str, dict[str, Any] | None]:
    """Resolve a review payload from ``content``/``diff`` OR ``staging_handle``.

    Returns ``(payload, error)``. Exactly one of the inline payload args
    and ``staging_handle`` may be set:

    - inline only -> return ``(inline_bytes, None)``.
    - staging_handle only -> resolve via :func:`reviewer.staging.resolve`,
      return ``(diff_bytes_decoded, None)`` for ``kind="diff"`` bundles.
      Today other kinds raise :class:`StagingNotImplemented` from the
      resolver — surfaced as an error envelope.
    - both set -> error envelope (ambiguous).
    - neither set -> error envelope ("required").

    Bundles store raw bytes; the review pipeline downstream operates on
    ``str``. Decode with ``errors="replace"`` rather than ``strict`` so a
    diff that picked up an odd byte (rare but possible — non-UTF-8
    paths, binary-section markers under ``--binary``) reaches the
    reviewer rather than failing the resolve. The diff content is for
    prompt assembly, not byte-identity reconstruction.
    """
    inline_payload = _resolve_payload_arg(args, prefer=prefer)
    staging_handle = args.get("staging_handle")

    alias = "diff" if prefer == "content" else "content"

    # Treat empty/whitespace staging_handle as *unset*, not "present
    # but invalid". The skill schema defaults staging_handle to ""
    # (same shape as every other optional string arg); a caller that
    # serializes defaults shouldn't see their inline diff= call
    # rejected because the empty default looks like a bad handle.
    if isinstance(staging_handle, str) and not staging_handle.strip():
        staging_handle = None
    elif staging_handle is not None and not isinstance(staging_handle, str):
        return ("", {"error": "staging_handle must be a string"})

    if inline_payload and staging_handle:
        return ("", {
            "error": (
                f"pass exactly one of {prefer}/{alias} or staging_handle, "
                "not both"
            )
        })

    if staging_handle:
        try:
            bundle = resolve_staging_handle(staging_handle)
        except StagingHandleError as exc:
            return ("", {"error": f"staging_handle: {exc}"})
        except StagingNotImplemented as exc:
            return ("", {"error": f"staging_handle: {exc}"})
        return (
            bundle.diff_bytes.decode("utf-8", errors="replace"),
            None,
        )

    if not inline_payload:
        return ("", {
            "error": (
                f"{prefer} (or {alias}, or staging_handle) is required "
                "and must be a non-empty string"
            )
        })

    return (inline_payload, None)


def _coerce_default_models(val: Any) -> dict[str, str]:
    """Coerce ``config['default_models']`` to a ``dict[str, str]``.

    The bus boundary may deliver any YAML-shape (None, list, int,
    nested dict) under that key; the selector contract is a flat
    ``backend -> model`` mapping. Non-dict inputs collapse to an
    empty dict so a misconfigured ``config.yaml`` falls through to
    the legacy ``default_model`` path rather than crashing the
    selector. Non-string keys / values are skipped silently — same
    "treat malformed as absent" pattern used elsewhere in this
    module.
    """
    if not isinstance(val, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in val.items():
        if isinstance(k, str) and isinstance(v, str):
            out[k] = v
    return out


def _positive_float_or_none(val: Any) -> float | None:
    """Coerce ``val`` to a positive float, or None when it's falsy/invalid.

    The ``usage_summary`` skill accepts ``since``/``until`` as floats
    with a default of 0. Treating 0 as "no filter" lets callers omit
    the field on the bus wire without constructing explicit nulls.
    """
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _policy_input_for(
    *,
    kind: str,
    content: str,
    context: dict[str, Any],
    audience: Audience = "agent_consumption",
    latency_priority: bool = False,
) -> PolicyInput:
    """Build a :class:`PolicyInput` from the pieces available in the handler.

    Callers can supply authoritative ``diff_line_count`` /
    ``diff_file_count`` / ``profile`` in ``context``; otherwise they're
    estimated from ``content`` (for diffs) or left empty. ``audience``
    drives the distill half of :func:`reviewer.rules.evaluate` (the
    provider half ignores it). ``latency_priority`` carries the ``fast``
    skill hint into the rule table (the fast-tier rule is scoped to
    ``pr_diff``, so it's inert for other kinds).
    """
    est_lines, est_files = _estimate_diff_size(content, kind)
    return PolicyInput(
        kind=kind,
        diff_line_count=int(context.get("diff_line_count") or est_lines),
        diff_file_count=int(context.get("diff_file_count") or est_files),
        profile=(
            context.get("profile")
            if isinstance(context.get("profile"), dict)
            else None
        ),
        audience=audience,
        latency_priority=latency_priority,
    )


class ReviewerAgent(BaseAgent):
    """Bus-native reviewer agent.

    Exposes ``review_text`` + ``review_diff`` skills. Provider selection
    uses the stubbed :class:`ProviderSelector` — caller override wins,
    config default otherwise. Rule-table routing joins once WU4 merges.

    The agent lazily constructs its provider selector on first use from
    its ``config.yaml``. Tests inject a pre-built selector via the
    ``selector=`` kwarg to avoid touching real Ollama / Claude CLI
    subprocesses.
    """

    # Cold-start orientation surface (fr_khonliang-bus-lib_6a82732c).
    WELCOME = Welcome(
        role="cross-vendor code review authority",
        mission=(
            "Reviews diffs, PRs, and free-form code/text via pluggable LLM "
            "backends (Ollama / Claude CLI / OpenAI). Produces structured "
            "findings (severity / category / location / observation / "
            "suggestion). Hot path is local Ollama (qwen2.5-coder:14b "
            "default — 83% accuracy / 0 external tokens per the 2026-04-22 "
            "benchmark). External LLMs are escalation, not default."
        ),
        not_responsible_for=[
            "code authorship (Claude session via developer)",
            "FR / spec / milestone lifecycle (developer)",
            "ingestion (researcher)",
        ],
        delegates_to={
            "developer": "PR + branch lifecycle around the review",
            "store": "review-finding artifacts (planned per fr_reviewer_127af052)",
        },
        entry_points=[
            WelcomeEntryPoint(
                skill="review_diff",
                when_to_use="review a raw git diff (preferred for pre-push checks; pass diff bytes, not summaries)",
            ),
            WelcomeEntryPoint(
                skill="review_pr",
                when_to_use="review a GitHub PR by URL — fetches the diff and PR metadata",
            ),
            WelcomeEntryPoint(
                skill="review_text",
                when_to_use="review free-form code or text snippets that aren't a diff or PR",
            ),
            WelcomeEntryPoint(
                skill="review_artifact",
                when_to_use="review a planning artifact (FR / spec / milestone) as a full document with a per-kind rubric",
            ),
            WelcomeEntryPoint(
                skill="usage_summary",
                when_to_use="token + cost summary across recent calls; useful for budget tracking",
            ),
        ],
    )

    agent_id = "reviewer-primary"
    agent_type = "reviewer"
    module_name = "reviewer.agent"

    def __init__(
        self,
        *,
        selector: ProviderSelector | None = None,
        registry: ProviderRegistry | None = None,
        usage_store: UsageStore | None = None,
        github_client: ReviewerGithubClient | None = None,
        github_app_client: ReviewerGithubClient | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._injected_selector = selector
        self._cached_selector: ProviderSelector | None = None
        self._injected_registry = registry
        self._cached_registry: ProviderRegistry | None = None
        self._injected_store = usage_store
        self._cached_store: UsageStore | None = None
        self._injected_github = github_client
        self._cached_github: ReviewerGithubClient | None = None
        self._injected_github_app = github_app_client

    @cached_property
    def _artifact_store(self) -> StoreClient | None:
        artifacts = self._load_config().get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise ValueError("artifacts must be a mapping")
        backend = artifacts.get("backend", "bus")
        if backend == "store":
            from khonliang_bus.store_client import StoreClient

            return StoreClient(self)
        if backend != "bus":
            raise ValueError("artifacts.backend must be 'bus' or 'store'")
        return None

    async def start(self) -> None:
        """Eager-init the usage store so the SQLite file lands on launch.

        Operators rely on seeing ``data/reviewer.db`` appear as soon as
        the agent boots (for tailing, backups, monitoring) rather than
        waiting for the first skill call to create it lazily.
        The separate GitHub App client loads its PEM eagerly; the regular
        GitHub client and provider selector stay lazy.
        """
        _ = self._artifact_store
        # _ensure_usage_store is idempotent; tests that inject an
        # in-memory store skip the filesystem touch entirely.
        try:
            self._ensure_usage_store()
        except Exception as exc:
            logger.warning("reviewer usage store init failed at start(): %s", exc)
        _ = self._github_app
        await super().start()

    # -- skill surface -------------------------------------------------

    def register_skills(self) -> list[Skill]:
        return [
            Skill(
                "review_text",
                "Run a review over arbitrary content. Returns structured "
                "findings + usage record. The payload may be passed "
                "inline as `content` (canonical) or `diff` (alias "
                "accepted for callers coming from the `review_diff` "
                "shape — both may be supplied, canonical wins on tie), "
                "OR out-of-band via `staging_handle` (byte handoff from "
                "kh-stage, e.g. `fs:<uuid>` — closes "
                "fr_reviewer_800e851d). The inline group "
                "(`content`/`diff`) is mutually exclusive with "
                "`staging_handle`; at least one path must carry a "
                "non-empty payload.",
                {
                    "kind": {"type": "string", "required": True},
                    # Canonical payload field. ``diff`` is also accepted
                    # as an alias so callers don't have to remember
                    # which shape this skill uses; the handler resolves
                    # whichever is non-empty (content wins on tie).
                    "content": {"type": "string", "default": ""},
                    "diff": {"type": "string", "default": ""},
                    # Out-of-context byte handoff (fr_reviewer_800e851d).
                    # Shape: ``<backend>:<id>`` where backend is ``fs``
                    # today (bundle under /var/lib/khonliang/staging/)
                    # or ``store`` (reserved). Mutually exclusive with
                    # content/diff.
                    "staging_handle": {"type": "string", "default": ""},
                    "instructions": {"type": "string", "default": ""},
                    "context": {"type": "object", "default": {}},
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    # fast: latency-priority pre-push *gate* hint. true =
                    # pin the fast, VRAM-resident local tier
                    # (deepseek-coder-v2:16b today) even for large pr_diffs
                    # that would otherwise escalate to Claude — trading
                    # review rigor for speed on a quick local pass. Only
                    # consulted on the rule-table path (no explicit
                    # backend/model override) and only for kind="pr_diff"
                    # (artifact reviews still reach Claude). NB: forces the
                    # local tier but does not by itself make a *large*
                    # review quick — a big diff still gets a large context
                    # window and can be slow under GPU contention; the
                    # timeout→skip degradation is the backstop there.
                    "fast": {"type": "boolean", "default": False},
                    # region_sweep: opt-in anti-cascade prompt mode
                    # (fr_khonliang-reviewer_8fb20f1f). true = when the diff
                    # introduces a NEW predicate / state field / guard /
                    # invariant, instruct the reviewer to enumerate EVERY
                    # affected site (in the diff + provided context) in ONE
                    # pass instead of surfacing one per round — collapsing a
                    # multi-round review cascade (dog_25d57a12) toward ~2
                    # rounds. Prompt-level sweep only (no static call-site /
                    # AST analysis); the instruction is diff-shaped so it fires
                    # only for kind="pr_diff" (a doc/pr_description/artifact
                    # review has no hunks/paths/lines to anchor to). Explicitly
                    # PARTIAL: the review-loop driver side (dog_8f702fdc) is
                    # separate.
                    "region_sweep": {"type": "boolean", "default": False},
                    # scoring_mode: review output shape
                    # (fr_khonliang-reviewer_a585ea3d). "holistic" (default) =
                    # the current single summary + findings review.
                    # "binary_questions" = ALSO decompose the review into a
                    # fixed set of per-dimension yes/no verdicts (correctness,
                    # security, error_handling, tests, performance, clarity),
                    # returned as a `verdicts` array from which a per-dimension
                    # and overall score is derivable (BinEval, arxiv:2606.27226).
                    # Only affects kind="pr_diff" (the questions evaluate a
                    # diff); one structured model call, not N. Unknown value =>
                    # structured error. Single-pass review only: evaluator_hot
                    # preserves verdicts (its filter call runs WITHOUT the
                    # verdicts schema), while consensus_runs>1 is REJECTED with
                    # a structured error — cross-run verdict reconciliation
                    # (same-model variance) is a follow-up FR.
                    "scoring_mode": {"type": "string", "default": "holistic"},
                    # verdict_probe: opt-in cross-model disagreement capture
                    # (fr_khonliang-reviewer_a585ea3d PR C). "" (default) = off.
                    # "<backend>" or "<backend>:<model>" = after a successful
                    # binary_questions review, re-run the SAME request on the
                    # named provider (the explicit "escalated pass" — there is
                    # no implicit escalation mechanism) and persist a
                    # per-dimension (question, local_answer, probe_answer)
                    # disagreement record to the store for later prompt-rule
                    # tuning. Storage only: the primary ReviewResult is
                    # returned UNCHANGED, and every probe failure (provider
                    # error, coverage failure, store write) is fail-open.
                    # Requires scoring_mode="binary_questions" AND
                    # kind="pr_diff" (the only combination that produces
                    # verdicts to compare) — otherwise a structured error.
                    # Rejected with consensus_runs>1 (no single verdict set to
                    # compare against). The tuning loop that consumes these
                    # records is a follow-up FR.
                    "verdict_probe": {"type": "string", "default": ""},
                    "request_id": {"type": "string", "default": ""},
                    "metadata": {"type": "object", "default": {}},
                    # severity_floor: drop findings below this severity
                    # from the returned result. "" = no skill-arg
                    # override (fall through to config then default
                    # "nit"). Valid values: "nit"|"comment"|"concern".
                    "severity_floor": {"type": "string", "default": ""},
                    # audience: distill-pipeline output-shape selector.
                    # "" / unset = "agent_consumption" (low aggression,
                    # the safe default). "audit_corpus" short-circuits
                    # the entire pipeline so audit / benchmark callers
                    # receive raw provider output. "github_comment" /
                    # "developer_handoff" / "human_review" reserved
                    # for future shaping transforms.
                    "audience": {"type": "string", "default": ""},
                    # body_mode / max_findings / dedup: per-call distill
                    # overrides; "" / 0 / unset = no override (the rule-table
                    # audience value applies). body_mode shapes body+summary
                    # length ("compact"|"brief"|"full"); max_findings caps
                    # the returned count (positive int); dedup collapses
                    # duplicates ("none"|"exact"|"title_substring";
                    # "semantic" is reserved and rejected).
                    "body_mode": {"type": "string", "default": ""},
                    "max_findings": {"type": "integer", "default": 0},
                    "dedup": {"type": "string", "default": ""},
                    # num_ctx: per-call Ollama context-window override.
                    # 0 / unset = no skill-arg override; provider falls
                    # through to its config default and then the
                    # auto-bump heuristic. Positive int pins the
                    # provider's num_ctx for this call (useful for
                    # measurement runs that hold the axis constant).
                    # Other backends ignore this field.
                    "num_ctx": {"type": "integer", "default": 0},
                    # format: per-call Ollama structured-output toggle.
                    # "" / unset = no skill-arg override; provider
                    # falls through to its config default. "json" =
                    # enforce JSON-formatted output via Ollama's
                    # native ``format`` parameter (grammar-constrained
                    # decoding). Used by callers that route findings
                    # through small models which otherwise produce
                    # mixed output (per the 2026-04-22 evaluator-gate
                    # experiment). Other backends ignore this field.
                    "format": {"type": "string", "default": ""},
                    # consensus_runs: number of parallel provider
                    # invocations whose findings get consolidated by
                    # overlap. 1 (default) = no consensus; single
                    # provider call. >1 = run N times concurrently and
                    # keep findings appearing in >= consensus_min runs.
                    "consensus_runs": {"type": "integer", "default": 1},
                    # consensus_min: minimum run count a finding must
                    # appear in (under the same anchor key) to survive
                    # consolidation. Must be in [1, consensus_runs].
                    # 1 (default) = keep all findings (no real
                    # filtering), useful for warming up the consensus
                    # path; a strict majority is
                    # consensus_min = floor(runs/2)+1 — operators decide.
                    "consensus_min": {"type": "integer", "default": 1},
                    # evaluator_hot: optional second-pass filter over
                    # the consensus result's findings. "" (default)
                    # = no evaluator; the consensus result returns
                    # unchanged. "<backend>:<model>" = run the named
                    # provider over the candidate findings; only the
                    # findings the evaluator marks as real survive.
                    # Fail-open on evaluator error (keep all findings,
                    # log a warning). Escalation / cold tiers are a
                    # follow-up FR per the cb081fa8 split.
                    "evaluator_hot": {"type": "string", "default": ""},
                },
                since="0.1.0",
            ),
            Skill(
                "review_diff",
                "Shortcut for review_text with kind='pr_diff'. The "
                "payload may be passed inline as `diff` (canonical) or "
                "`content` (alias — both may be supplied, canonical "
                "wins on tie), OR out-of-band via `staging_handle` "
                "(byte handoff from kh-stage, e.g. `fs:<uuid>` — "
                "closes fr_reviewer_800e851d). The inline group "
                "(`diff`/`content`) is mutually exclusive with "
                "`staging_handle`; at least one path must carry a "
                "non-empty payload.",
                {
                    # Canonical payload field. ``content`` is also
                    # accepted as an alias.
                    "diff": {"type": "string", "default": ""},
                    "content": {"type": "string", "default": ""},
                    # Out-of-context byte handoff (fr_reviewer_800e851d);
                    # mutually exclusive with diff/content. See
                    # ``review_text`` schema for shape.
                    "staging_handle": {"type": "string", "default": ""},
                    "instructions": {"type": "string", "default": ""},
                    "context": {"type": "object", "default": {}},
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    # fast: latency-priority pre-push gate hint — pin the
                    # fast resident local tier even for large diffs. See the
                    # review_text schema for the full semantics + caveats.
                    "fast": {"type": "boolean", "default": False},
                    # region_sweep: opt-in anti-cascade prompt mode. See the
                    # review_text schema for full semantics
                    # (fr_khonliang-reviewer_8fb20f1f).
                    "region_sweep": {"type": "boolean", "default": False},
                    # scoring_mode: see the review_text schema for full
                    # semantics (fr_khonliang-reviewer_a585ea3d).
                    # "holistic" (default) | "binary_questions".
                    "scoring_mode": {"type": "string", "default": "holistic"},
                    # verdict_probe: opt-in cross-model disagreement capture.
                    # See the review_text schema for full semantics
                    # (fr_khonliang-reviewer_a585ea3d PR C).
                    "verdict_probe": {"type": "string", "default": ""},
                    "request_id": {"type": "string", "default": ""},
                    "metadata": {"type": "object", "default": {}},
                    "severity_floor": {"type": "string", "default": ""},
                    "audience": {"type": "string", "default": ""},
                    "body_mode": {"type": "string", "default": ""},
                    "max_findings": {"type": "integer", "default": 0},
                    "dedup": {"type": "string", "default": ""},
                    "num_ctx": {"type": "integer", "default": 0},
                    "format": {"type": "string", "default": ""},
                    "consensus_runs": {"type": "integer", "default": 1},
                    "consensus_min": {"type": "integer", "default": 1},
                    "evaluator_hot": {"type": "string", "default": ""},
                },
                since="0.1.0",
            ),
            Skill(
                "review_pr",
                "Fetch a GitHub PR diff + metadata, run review_text over it, "
                "and post the result as a GitHub PR review. Returns the "
                "ReviewResult augmented with the posted-review info (or a "
                "dry-run payload when dry_run=true).",
                {
                    "repo": {"type": "string", "required": True},
                    "pr_number": {"type": "integer", "required": True},
                    "instructions": {"type": "string", "default": ""},
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    "dry_run": {"type": "boolean", "default": False},
                    "event": {"type": "string", "default": "COMMENT"},
                    "severity_floor": {"type": "string", "default": ""},
                    # scoring_mode: forwarded to the internal review_text
                    # pass over the code diff (fr_khonliang-reviewer_a585ea3d
                    # PR C — deferred from PR B). "holistic" (default) |
                    # "binary_questions". Applies to the diff pipeline only;
                    # the artifact pipeline (spec files) never emits verdicts.
                    # ``verdict_probe`` is deliberately NOT exposed here —
                    # keep the review_pr surface minimal (future work).
                    "scoring_mode": {"type": "string", "default": "holistic"},
                },
                since="0.1.0",
            ),
            Skill(
                "review_artifact",
                "Review a planning artifact (FR / spec / milestone) as a full "
                "document with a per-kind rubric — sibling to review_diff for "
                "the diff path. `kind` (fr|spec|milestone) and `project` are "
                "required. Provide the artifact body by exactly one of: "
                "`content` (raw markdown), `path` + `repo_root` + `base_sha` "
                "(resolved from base-branch HEAD via git show), or `artifact_id` "
                "(fetched from the store — e.g. a milestone draft_spec, so a "
                "freshly-proposed artifact is reviewable without a disk commit). "
                "spec/milestone route to claude_cli, fr to ollama qwen. Findings "
                "anchor to a named `section` rather than a diff line. "
                "`related_fr_ids` (FR ids the artifact references) are "
                "cross-checked against the developer store — dangling or "
                "archived references become concern findings; if `ms_id` is "
                "given without `related_fr_ids`, the milestone's FR cluster is "
                "fetched and cross-checked. For a `spec` with an `ms_id`, the "
                "spec body is also fuzzy-checked against that cluster for drift "
                "(FRs the spec omits, near-miss id typos, or FRs it references "
                "outside the milestone). On success the "
                "result is persisted as a store artifact (append-only review "
                "history) and its id returned as `review_artifact_id`; pass "
                "`persist=false` to skip.",
                {
                    "kind": {"type": "string", "required": True},
                    "project": {"type": "string", "required": True},
                    "content": {"type": "string", "default": ""},
                    "path": {"type": "string", "default": ""},
                    "repo_root": {"type": "string", "default": ""},
                    "base_sha": {"type": "string", "default": ""},
                    # Bus-artifact ingestion (e.g. a milestone draft_spec).
                    "artifact_id": {"type": "string", "default": ""},
                    # Optional provenance threaded into finding metadata + the
                    # persisted review record.
                    "fr_id": {"type": "string", "default": ""},
                    "spec_id": {"type": "string", "default": ""},
                    "ms_id": {"type": "string", "default": ""},
                    # FR ids the artifact references (e.g. a milestone's
                    # cluster). Each is cross-checked against the developer FR
                    # store; dangling / archived references become concern
                    # findings appended to the review.
                    "related_fr_ids": {"type": "array", "default": []},
                    # Persist the result as a store artifact (default true).
                    "persist": {"type": "boolean", "default": True},
                    "instructions": {"type": "string", "default": ""},
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    "request_id": {"type": "string", "default": ""},
                    "severity_floor": {"type": "string", "default": ""},
                    "num_ctx": {"type": "integer", "default": 0},
                },
                since="0.3.0",
            ),
            Skill(
                "list_reviews",
                "Enumerate persisted artifact-review records (from review_artifact). "
                "Filter by object id (`fr_id` / `spec_id` / `ms_id`), `project`, "
                "and `since_days` recency; newest first, capped by `limit` "
                "(default 50). Returns `{reviews: [{review_artifact_id, "
                "created_at, title, size_bytes, metadata}], count}`. Read-only.",
                {
                    "fr_id": {"type": "string", "default": ""},
                    "spec_id": {"type": "string", "default": ""},
                    "ms_id": {"type": "string", "default": ""},
                    "project": {"type": "string", "default": ""},
                    "since_days": {"type": "number", "default": 0},
                    "limit": {"type": "integer", "default": 50},
                },
                since="0.3.0",
            ),
            Skill(
                "get_review",
                "Fetch a single persisted review by `review_artifact_id` (from "
                "list_reviews / a review_artifact result). Returns the parsed "
                "ReviewResult under `review` (or `raw` text if it doesn't parse) "
                "plus the store `artifact` metadata. Read-only.",
                {
                    "review_artifact_id": {"type": "string", "required": True},
                },
                since="0.3.0",
            ),
            Skill(
                "sign_off_trailer",
                "Format an Agent-Reviewed-by trailer line from a "
                "ReviewResult. Two call shapes: (a) result-only — "
                "pass `result` (a ReviewResult dict) to format the "
                "trailer from a review the caller already has; "
                "(b) pass-through — pass review_text/review_diff "
                "args (kind/content/diff/...) to run a review "
                "internally and format the trailer in one call. "
                "Returns {verdict, trailer_line}; the caller "
                "stitches trailer_line into a commit message.",
                {
                    # Result-only path: the caller passes a
                    # serialized ReviewResult dict here. When set,
                    # the pass-through path is bypassed.
                    "result": {"type": "object", "default": {}},
                    # Pass-through path: same shape as review_text /
                    # review_diff. The handler runs review_text
                    # internally then formats the trailer from the
                    # resulting ReviewResult.
                    "kind": {"type": "string", "default": ""},
                    "content": {"type": "string", "default": ""},
                    "diff": {"type": "string", "default": ""},
                    # Out-of-context byte handoff (fr_reviewer_800e851d).
                    # Pass-through mode resolves it via review_text.
                    "staging_handle": {"type": "string", "default": ""},
                    "instructions": {"type": "string", "default": ""},
                    "context": {"type": "object", "default": {}},
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    "request_id": {"type": "string", "default": ""},
                    "metadata": {"type": "object", "default": {}},
                    "severity_floor": {"type": "string", "default": ""},
                    # Optional formatting kwargs:
                    "role": {"type": "string", "default": "khonliang-reviewer"},
                    "reason": {"type": "string", "default": ""},
                },
                since="0.1.0",
            ),
            Skill(
                "usage_summary",
                "Aggregated token usage + estimated API cost grouped by "
                "(backend, model). All filters optional; omit to summarize "
                "the full history.",
                {
                    "backend": {"type": "string", "default": ""},
                    "model": {"type": "string", "default": ""},
                    "since": {"type": "number", "default": 0},
                    "until": {"type": "number", "default": 0},
                },
                since="0.1.0",
            ),
            Skill(
                "list_models",
                "Enumerate registered review backends + their declared "
                "models. Each entry includes a cheap availability hint "
                "(binary on PATH, auth file present, etc.) — does NOT "
                "exercise any model. Use this to discover the surface "
                "before picking a `backend` / `model` for review_text / "
                "review_diff / review_pr, or to drive a benchmark sweep.",
                {
                    # Optional filter: when set, return only the matching
                    # backend (or empty list when unknown). Empty string
                    # means "no filter" (return all).
                    "backend": {"type": "string", "default": ""},
                },
                since="0.1.0",
            ),
        ]

    @handler("review_text")
    async def handle_review_text(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._review_text(args)

    async def _review_text(
        self, args: dict[str, Any], *, evidence: PRReviewEvidence | None = None,
        unit: str = "",
    ) -> dict[str, Any]:
        kind = str(args.get("kind") or "").strip()
        if not kind:
            return {"error": "kind is required"}

        # Accept ``content`` (canonical), ``diff`` (alias), or
        # ``staging_handle`` (out-of-context byte handoff via the
        # kh-stage CLI — closes fr_reviewer_800e851d). The inline group
        # (``content``/``diff``) is mutually exclusive with
        # ``staging_handle`` — supply one or the other, not both; the
        # resolver returns an error envelope on that ambiguity, on
        # malformed handles, or on unimplemented bundle kinds. The two
        # inline names are NOT mutually exclusive: both may be present,
        # and ``content`` wins on a tie so the canonical name stays
        # authoritative.
        content, payload_error = _resolve_payload_or_staging(args)
        if payload_error is not None:
            return payload_error

        caller_backend = args.get("backend") or None
        # Preserve an explicit empty-string model: ``model=""`` means
        # "let the provider apply its own default", which is the
        # semantic ``ProviderSelector.select()`` honors when the
        # caller passes ``model is not None``. Coalescing ``""`` to
        # ``None`` here would silently route the caller back into the
        # default-resolution rules, defeating the explicit signal.
        # ``None`` (key absent / wrong type) still maps to ``None``;
        # only non-string values are filtered out.
        raw_model = args.get("model")
        caller_model = raw_model if isinstance(raw_model, str) else None
        context = _as_dict(args.get("context"))
        # ``fast``: latency-priority pre-push gate hint. Only a real ``True``
        # enables it — the bus delivers a bool for a boolean-typed field, and
        # any non-bool (string, int, absent) defensively reads as "off". Only
        # consulted on the rule-table path (no caller backend/model override),
        # where it pins the fast resident tier for pr_diff reviews.
        latency_priority = args.get("fast") is True
        # ``region_sweep`` (fr_khonliang-reviewer_8fb20f1f): opt-in anti-cascade
        # prompt mode. Like ``fast``, only a real ``True`` enables it; any
        # non-bool defensively reads as "off". Unlike ``fast`` it is purely a
        # prompt concern (threaded to build_review_prompt via reserved
        # metadata below) — it does NOT enter the rule table / provider
        # selection. Whether it actually fires is further gated in
        # build_review_prompt to kind="pr_diff" (the instruction is
        # diff-shaped).
        region_sweep = args.get("region_sweep") is True
        # ``scoring_mode`` (fr_khonliang-reviewer_a585ea3d): resolve + validate
        # up-front so an unknown value surfaces a structured error before we
        # spend a provider call (mirrors the audience / severity_floor eager
        # validation). ``binary_questions`` is a pure prompt+schema concern —
        # like region_sweep it does NOT enter the rule table / provider
        # selection, and build_review_prompt further gates it to kind="pr_diff".
        try:
            scoring_mode = _resolve_scoring_mode(args.get("scoring_mode"))
        except ScoringModeError as exc:
            return {"error": str(exc)}
        binary_questions = scoring_mode == "binary_questions"

        # Load ``.reviewer/config.yaml`` **once** per review. Both the
        # severity_floor resolver and the example_format resolver
        # consult the same file via the same git-show plumbing; loading
        # independently would double the ``git show`` + YAML-parse cost
        # on every review with ``repo_root``/``base_sha`` hints.
        # ``None`` when context lacks hints OR the config is unreachable —
        # the resolvers handle that case by falling through to defaults.
        repo_cfg = _load_repo_config_from_context(context)

        # Resolve an *explicit* severity_floor override up-front so a
        # validation error surfaces before we spend a provider call. The
        # ``skill_arg`` step validates eagerly (the caller typo'd); the
        # config-layer step validates because operators can typo their YAML
        # too. Returns ``None`` when neither is set, so the rule-table
        # audience floor (resolved below) fills the gap — full precedence is
        # skill arg → .reviewer/config.yaml → rule-table audience floor →
        # "nit".
        try:
            override_floor = self._severity_floor_override(args, repo_cfg)
        except SeverityFloorError as exc:
            return {"error": str(exc)}

        try:
            effective_audience = _resolve_audience(args.get("audience"))
        except AudienceError as exc:
            return {"error": str(exc)}

        # Per-call distill overrides (each None when unset → the rule-table
        # audience value applies). Resolved up-front so a bad value fails
        # before we spend a provider call.
        try:
            override_body_mode = _resolve_body_mode_override(args.get("body_mode"))
            override_dedup = _resolve_dedup_override(args.get("dedup"))
            override_max_findings = _resolve_max_findings_override(
                args.get("max_findings")
            )
        except DistillOverrideError as exc:
            return {"error": str(exc)}

        try:
            selector = self._ensure_selector()
            # ``is not None`` (not truthiness) so explicit ``model=""``
            # — meaning "let the provider apply its own default" —
            # takes the caller-override branch instead of falling
            # through to rule-table resolution.
            if caller_backend is not None or caller_model is not None:
                provider, chosen_model = selector.select(
                    backend=caller_backend, model=caller_model
                )
                selection_reason = "caller override"
                # Provider is caller-pinned, but distill shaping still
                # comes from the audience rule table.
                base_distill = decide_distill(effective_audience, kind)
                if evidence is not None:
                    evidence.independent(candidate_model(provider, chosen_model), report=True)
            else:
                # One rule-table query yields both the provider decision
                # AND the audience-shaped distill config — callers never
                # split the query across two surfaces (fr_reviewer_de1694a8).
                decision, base_distill = evaluate(
                    _policy_input_for(
                        kind=kind,
                        content=content,
                        context=context,
                        audience=effective_audience,
                        latency_priority=latency_priority,
                    )
                )
                if evidence is not None:
                    candidate = await self._independent_local_candidate(
                        selector, decision.backend, decision.model, evidence,
                    )
                    if candidate is None:
                        return {
                            "disposition": "advisory",
                            "summary": "No available independent local reviewer.",
                            "findings": [],
                        }
                    provider, chosen_model = candidate
                else:
                    provider, chosen_model = selector.select(
                        backend=decision.backend, model=decision.model
                    )
                selection_reason = f"rule-table: {decision.reason}"
                # Operator opt-out (codex round-3 P1): the rule table's
                # local-tier rows are code constants, so an operator who
                # sets ``default_provider`` to a non-tabbyapi backend in
                # config.yaml — the documented way to opt out of the
                # resident engine — must win over the constant for
                # default-routed local reviews. Scoped to tabbyapi
                # decisions (every tabbyapi row IS a local-tier row);
                # cloud/claude escalation rows are untouched.
                if evidence is None and getattr(provider, "name", "") == "tabbyapi":
                    configured = str(
                        self._load_config().get("default_provider") or ""
                    ).strip()
                    if (
                        configured
                        and configured != "tabbyapi"
                        and configured in selector.providers
                    ):
                        # model=None (not ""): fall through the selector's
                        # default-resolution rules so a configured
                        # ``default_models[<backend>]`` / paired
                        # ``default_model`` is honored on the reroute
                        # (codex round-4 P2); "" would skip straight to
                        # the provider-level default.
                        provider, chosen_model = selector.select(
                            backend=configured, model=None
                        )
                        selection_reason += (
                            f" → operator default_provider={configured}"
                        )
                # Graceful degrade when the resident engine can't serve
                # (codex round-1/round-2 P1s on the fr_0e7ccff1 PR): a
                # rule-table decision for a tabbyapi that is UNPROVISIONED
                # (no key discoverable → no engine on this host) or
                # UNAVAILABLE (key present but the service is stopped /
                # unreachable) would deterministically fail every
                # default-routed review. Re-route to the ollama tier that
                # used to serve these reviews. The availability probe is a
                # ~1-2ms loopback GET against the engine's unauthenticated
                # /health route. Scoped to the rule-table branch only — a
                # caller who explicitly pins ``backend=tabbyapi`` gets the
                # honest error, not a silent substitution.
                if (
                    evidence is None
                    and getattr(provider, "name", "") == "tabbyapi"
                    and hasattr(provider, "is_available")
                    and "ollama" in selector.providers
                    and not await provider.is_available()
                ):
                    # model=None for the same selector-default fall-through
                    # as the opt-out branch above (codex round-4 P2).
                    provider, chosen_model = selector.select(
                        backend="ollama", model=None
                    )
                    selection_reason += (
                        " → degraded to ollama (tabbyapi unavailable)"
                    )
        except UnknownBackendError as exc:
            return {"error": str(exc)}

        # The distill config comes from the rule table per audience
        # (body_mode / max_findings / dedup / consensus / severity_floor).
        # Per-call skill-arg overrides win over the rule-table baseline;
        # absent an override, the audience value applies. For severity_floor
        # the precedence chain is caller arg → .reviewer/config.yaml →
        # rule-table audience floor → "nit"; body_mode / max_findings /
        # dedup are caller-arg → rule-table audience value.
        distill_overrides: dict[str, Any] = {
            "severity_floor": (
                override_floor if override_floor is not None
                else base_distill.severity_floor
            ),
        }
        if override_body_mode is not None:
            distill_overrides["body_mode"] = override_body_mode
        if override_max_findings is not None:
            distill_overrides["max_findings"] = override_max_findings
        if override_dedup is not None:
            distill_overrides["dedup"] = override_dedup
        distill_config = dataclass_replace(base_distill, **distill_overrides)

        logger.debug(
            "reviewer.select: backend=%s model=%s reason=%s kind=%s",
            provider.name,
            chosen_model,
            selection_reason,
            kind,
        )

        # Strip any ``_khonliang_*`` keys from caller-supplied metadata
        # before merge — those are reserved for in-process passthrough
        # from the agent to the provider (see ``_RESERVED_METADATA_PREFIX``).
        # A caller cannot be allowed to inject a value for e.g.
        # ``_khonliang_repo_prompts``: providers forward it into
        # :func:`build_review_prompt` expecting a :class:`RepoPrompts`
        # instance the agent just loaded from a trusted base SHA.
        metadata = {
            **_strip_reserved_metadata(_as_dict(args.get("metadata"))),
            "model": chosen_model,
        }
        if evidence is not None:
            metadata["_khonliang_receipt_review"] = True
        # ``num_ctx`` is plumbed through metadata so providers that
        # care about it (Ollama) can read it without changing the
        # ReviewRequest dataclass shape. Other backends ignore it.
        # 0 / unset = no skill-arg override; only forward positive
        # ints so the provider's resolution order treats the absent
        # case identically to "key not present".
        num_ctx_arg = args.get("num_ctx")
        if isinstance(num_ctx_arg, int) and not isinstance(num_ctx_arg, bool) and num_ctx_arg > 0:
            metadata["num_ctx"] = num_ctx_arg
        # ``format`` is plumbed the same way for Ollama's native
        # grammar-constrained decoding. Empty string = no skill-arg
        # override; any non-empty string is forwarded verbatim and
        # the provider's resolution order treats absence identically
        # to "key not present". Ollama validates the value server-side.
        format_arg = args.get("format")
        if isinstance(format_arg, str) and format_arg:
            metadata["format"] = format_arg

        # Repo-side prompt merge (FR fr_reviewer_92453047). Loaded here
        # rather than inside the provider so both Ollama and Claude-CLI
        # providers get the same merge behavior without re-implementing
        # the git-show plumbing. Graceful-absence: when context lacks
        # ``repo_root``/``base_sha``, both helpers return ``None`` and
        # providers fall back to the built-in prompt bytes.
        repo_prompts = _load_repo_prompts_from_context(context)
        # ``provider.name`` is the transport identifier (``ollama`` /
        # ``claude_cli``). ``.reviewer/models/<vendor>/`` is keyed on the
        # upstream model family (``ollama`` / ``anthropic``). Translate
        # so a repo's ``anthropic/_default.yaml: example_format: xml``
        # actually reaches Claude-backed reviews. Without this step the
        # resolver looks under ``claude_cli/`` (which will never exist)
        # and silently falls back to the markdown default.
        #
        # ``chosen_model`` can be the "" sentinel (resident-tier rule rows,
        # fr_khonliang-reviewer_0e7ccff1) meaning "let the provider apply
        # its own default" — each provider's own ``_resolve_model`` reads
        # ``self.config.default_model`` in that case. A repo config lookup
        # keyed on the LITERAL "" would only ever match a
        # ``.reviewer/models/<vendor>/<model>.yaml`` file also named "",
        # which cannot exist, so model-specific overrides silently never
        # apply on default-routed reviews (codex round-6 P2,
        # fr_khonliang-reviewer_388c943a). Resolve the same effective id the
        # provider will actually use before the lookup; the sentinel itself
        # is left untouched on ``metadata["model"]`` below — providers still
        # do their own resolution on the wire.
        effective_model = chosen_model or getattr(
            getattr(provider, "config", None), "default_model", ""
        )
        example_format = _resolve_example_format_from_config(
            repo_cfg,
            kind=kind,
            vendor=provider_to_vendor(provider.name),
            model=effective_model,
        )
        # Per-model num_ctx (MS-D fr_reviewer_2c751c3b Acceptance #2): only
        # fills in when the caller didn't already pass an explicit
        # num_ctx skill-arg (metadata["num_ctx"] set above) — caller
        # override remains the highest-precedence layer, same as
        # example_format's caller-vs-repo relationship. Falls through to
        # the provider's own providers.<backend>.num_ctx / auto-bump
        # heuristic when the repo carries no override either.
        if "num_ctx" not in metadata:
            repo_num_ctx = _resolve_num_ctx_from_config(
                repo_cfg,
                kind=kind,
                vendor=provider_to_vendor(provider.name),
                model=effective_model,
            )
            if repo_num_ctx is not None:
                metadata["num_ctx"] = repo_num_ctx
        if repo_prompts is not None:
            metadata[_METADATA_REPO_PROMPTS_KEY] = repo_prompts
        if example_format is not None:
            metadata[_METADATA_EXAMPLE_FORMAT_KEY] = example_format
        # Region-sweep passthrough (fr_khonliang-reviewer_8fb20f1f). Set the
        # reserved key only when the mode is on — the conditional-forward
        # pattern (mirroring num_ctx / format above) keeps the region_sweep-off
        # path byte-identical to today's prompt.
        if region_sweep:
            metadata[_METADATA_REGION_SWEEP_KEY] = True
        # Binary-questions passthrough (fr_khonliang-reviewer_a585ea3d). Set the
        # reserved key only when the mode is on — the conditional-forward
        # pattern (mirroring region_sweep above) keeps the holistic path
        # byte-identical to today's prompt + schema.
        if binary_questions:
            metadata[_METADATA_BINARY_QUESTIONS_KEY] = True

        request = ReviewRequest(
            kind=kind,
            content=content,
            instructions=str(args.get("instructions") or ""),
            context=context,
            metadata=metadata,
            request_id=str(args.get("request_id") or _generate_request_id()),
        )

        # Consensus path (fr_reviewer_cb081fa8 first cut). When
        # ``consensus_runs > 1`` the same request goes through the
        # provider N times in parallel and the surviving findings are
        # those that appeared (under the same anchor key) in at least
        # ``consensus_min`` runs. Single-run (the default) skips the
        # whole orchestration and follows the pre-FR fast path.
        consensus_runs = _coerce_consensus_int(
            args.get("consensus_runs"), default=1
        )
        consensus_min = _coerce_consensus_int(
            args.get("consensus_min"), default=1
        )
        # Cross-validation runs unconditionally (after coercion) so a
        # caller passing ``consensus_runs=1, consensus_min=2`` fails
        # fast rather than silently taking the single-call fast path —
        # ``min > runs`` is unsatisfiable regardless of which branch
        # would have executed. (Copilot R1 PR#37.)
        try:
            _validate_consensus(consensus_runs, consensus_min)
        except ConsensusError as exc:
            return {"error": str(exc)}
        # binary_questions + consensus is unsupported until cross-run verdict
        # reconciliation lands (follow-up FR to fr_khonliang-reviewer_a585ea3d):
        # _consolidate_consensus_results rebuilds the result from per-run
        # findings and would silently DROP every run's verdicts — the caller
        # asked for a scoring mode the response then doesn't carry. Reject the
        # combination with a structured error instead of a documented silent
        # drop (codex PR B R3 P1; no-silent-caps principle). Gated to
        # kind="pr_diff" — the only kind that emits verdicts (the prompt
        # section and schema variant are pr_diff-scoped), so a caller that
        # sets scoring_mode globally keeps consensus working on doc / fr /
        # spec reviews, where binary mode is a no-op (codex PR B R4 P2).
        if binary_questions and consensus_runs > 1 and kind == "pr_diff":
            return {
                "error": (
                    "scoring_mode='binary_questions' with consensus_runs>1 is "
                    "not supported yet: consensus consolidation would drop the "
                    "verdicts (cross-run verdict reconciliation is a follow-up "
                    "FR to fr_khonliang-reviewer_a585ea3d). Use holistic "
                    "consensus, or binary_questions with consensus_runs=1."
                )
            }

        # Pre-validate ``verdict_probe`` (fr_khonliang-reviewer_a585ea3d PR C)
        # BEFORE any provider call — same eager pattern as ``evaluator_hot``
        # below: a bad spec / unknown backend / meaningless combination must
        # not cost a review whose probe then can't run. Checks, in order:
        #
        # 1. Spec parses ('<backend>' or '<backend>:<model>').
        # 2. Backend is registered.
        # 3. Binary mode is ACTIVE for this request (scoring_mode=
        #    'binary_questions' AND kind='pr_diff' — the only combination
        #    that produces verdicts). A probe on any other request would
        #    compare verdict sets no pass will ever produce; reject rather
        #    than silently no-op (mirrors the binary+consensus rejection
        #    style above).
        # 4. consensus_runs == 1. Today this is defense-in-depth — check 3
        #    plus the binary+consensus rejection above already exclude the
        #    combination — but it stays explicit so that when cross-run
        #    verdict reconciliation lifts that rejection, verdict_probe ×
        #    consensus (WHICH run's verdicts compare against the probe?)
        #    doesn't silently become reachable with undefined semantics.
        verdict_probe_arg = args.get("verdict_probe")
        verdict_probe_active = bool(
            isinstance(verdict_probe_arg, str) and verdict_probe_arg
        )
        if verdict_probe_active:
            try:
                probe_backend, probe_model_arg = _parse_verdict_probe_spec(
                    verdict_probe_arg
                )
            except VerdictProbeError as exc:
                return {"error": str(exc)}
            if probe_backend not in self._ensure_selector().providers:
                return {
                    "error": (
                        f"verdict_probe backend={probe_backend!r} is not "
                        f"registered; known backends: "
                        f"{sorted(self._ensure_selector().providers)}"
                    )
                }
            if not (binary_questions and kind == "pr_diff"):
                return {
                    "error": (
                        "verdict_probe requires scoring_mode="
                        "'binary_questions' AND kind='pr_diff' — the only "
                        "combination that produces verdicts to compare "
                        f"(got scoring_mode={scoring_mode!r}, kind={kind!r})."
                    )
                }
            if consensus_runs > 1:
                return {
                    "error": (
                        "verdict_probe with consensus_runs>1 is not "
                        "supported: there is no single primary verdict set "
                        "to compare the probe pass against. Use "
                        "consensus_runs=1."
                    )
                }
            # Reject a probe that would compare a model against itself
            # (fr_khonliang-reviewer_fb86a297's "also fold in" item):
            # self-comparison always fully agrees, so it burns a whole
            # second pass (real compute — ``_run_verdict_probe`` records
            # usage even on skip) for a disagreement artifact that can
            # never disagree. Ordered AFTER the binary-mode/consensus
            # checks above (Copilot PR #75 review): those name a more
            # fundamental reason the probe is invalid, and should surface
            # first even when the caller's spec happens to also match the
            # primary — self-comparison is only a meaningful rejection once
            # every other precondition for a probe pass is already met.
            # Resolve BOTH sides' effective model — the primary's
            # ``chosen_model`` can itself be the "" provider-default
            # sentinel (fr_khonliang-reviewer_0e7ccff1's resident-tier rule
            # rows), so compare against what the provider will ACTUALLY
            # use, not the literal sentinel. Both resolutions go through
            # ``ProviderSelector.select``, a pure dict lookup with no
            # provider I/O, so this check costs nothing extra.
            primary_effective_model = chosen_model or getattr(
                getattr(provider, "config", None), "default_model", ""
            )
            probe_provider_preview, probe_model_preview = (
                self._ensure_selector().select(
                    backend=probe_backend, model=probe_model_arg
                )
            )
            probe_effective_model = probe_model_preview or getattr(
                getattr(probe_provider_preview, "config", None),
                "default_model",
                "",
            )
            if (
                probe_provider_preview.name == provider.name
                and probe_effective_model == primary_effective_model
            ):
                return {
                    "error": (
                        f"verdict_probe={verdict_probe_arg!r} resolves to "
                        f"the same (backend, model) as the primary review "
                        f"({provider.name!r}, {primary_effective_model!r}) "
                        "— a model always agrees with itself, so this "
                        "probe can never produce a disagreement artifact. "
                        "Pick a different backend/model."
                    )
                }

        # Pre-validate ``evaluator_hot`` BEFORE the consensus / provider
        # call so an invalid spec or unknown backend doesn't waste
        # tokens on a review whose result is then thrown away.
        # (Copilot R1 PR#38.) The validation is a cheap string parse
        # plus a dict lookup; running it twice (here and inside
        # ``_run_evaluator_hot``) is negligible defense-in-depth.
        evaluator_hot_arg = args.get("evaluator_hot")
        evaluator_hot_active = bool(
            isinstance(evaluator_hot_arg, str) and evaluator_hot_arg
        )
        if evaluator_hot_active:
            try:
                eval_backend, _ = _parse_evaluator_spec(evaluator_hot_arg)
                if eval_backend not in self._ensure_selector().providers:
                    raise EvaluatorError(
                        f"evaluator_hot backend={eval_backend!r} is not "
                        f"registered; known backends: "
                        f"{sorted(self._ensure_selector().providers)}"
                    )
            except EvaluatorError as exc:
                return {"error": str(exc)}

        if consensus_runs > 1:
            result = await self._run_consensus(
                provider, request, consensus_runs, consensus_min
            )
        else:
            result = await provider.review(request)

        if evidence is not None:
            evidence.record(unit, result)

        # Evaluator-hot pass (fr_reviewer_cb081fa8 second cut). Runs
        # AFTER consensus consolidation but BEFORE severity_floor —
        # the evaluator sees pre-floor findings so it can drop nits
        # the floor would have kept, and the floor filters the
        # evaluator-survived set so dual-filtering doesn't surprise
        # operators. The spec is already validated upfront so we
        # don't expect EvaluatorError here, but catch defensively in
        # case future code adds a runtime-only failure mode.
        if evaluator_hot_active:
            try:
                result = await self._run_evaluator_hot(
                    result, request, evaluator_hot_arg
                )
            except EvaluatorError as exc:
                # Defense in depth: still run the distill pipeline +
                # record consensus usage before surfacing the error
                # so the spend isn't lost.
                result = run_pipeline(result, distill_config)
                await self._record_usage(result)
                return {"error": str(exc)}

        # Run the distill pipeline at the edge of the return path
        # (fr_reviewer_de1694a8). The pipeline owns severity_floor
        # filtering + summary stripping + filtered_count bumping;
        # the ``audit_corpus`` audience short-circuits the whole
        # pipeline so audit / benchmark callers always see raw
        # provider output.
        result = run_pipeline(result, distill_config)
        await self._record_usage(result)

        # Cross-model disagreement capture (fr_khonliang-reviewer_a585ea3d
        # PR C). The probe runs after the primary result is fully shaped.
        # It is advisory: Store-mode persistence failures are reported
        # separately, without failing or modifying the primary verdicts.
        if verdict_probe_active:
            try:
                probe_error = await self._run_verdict_probe(result, request, verdict_probe_arg)
                if probe_error is not None:
                    return {**result.to_dict(), "verdict_probe_error": probe_error}
            except Exception as exc:
                logger.warning(
                    "reviewer.verdict_probe: probe pass failed (%s); "
                    "fail-open — primary result returned unchanged",
                    exc,
                )
        return result.to_dict()

    async def _run_consensus(
        self,
        provider: Any,
        request: ReviewRequest,
        runs: int,
        min_count: int,
    ) -> ReviewResult:
        """Run ``provider.review`` ``runs`` times in parallel, consolidate
        findings by overlap.

        First-cut behavior (the simple correct version):

        - Per-run requests carry a ``-r{i+1}`` suffix on
          ``request_id`` for the provider calls; the returned result
          always uses the base request id (per-run suffixes are
          internal plumbing only — see the merged-usage call below
          which rewrites ``request_id`` back to the base).
        - If ANY run errors, skip consolidation and return a new
          ``ReviewResult`` carrying the errored run's summary,
          disposition, error metadata, backend, and model, with
          ``findings=[]`` and usage merged across all completed runs
          (with disposition / error fields overridden from the
          failing run so failure analytics stay accurate). This is
          intentionally simple — partial-consensus over a degraded
          set is a future refinement.
        - Surviving findings preserve the canonical body from the
          first run that produced them. No body merging — averaging
          text would smooth features (see
          ``project_reviewer_distill_principle``).
        - Usage is recorded as a single merged event on the base
          ``request_id``; token counts sum across runs (true compute
          spend) and ``duration_ms`` is the max (concurrent
          wall-clock).
        """
        per_run_requests = [
            dataclass_replace(request, request_id=f"{request.request_id}-r{i + 1}")
            for i in range(runs)
        ]
        results = await asyncio.gather(
            *(provider.review(r) for r in per_run_requests)
        )
        first_errored = next((r for r in results if r.error), None)
        if first_errored is not None:
            # Surface the first error verbatim, but merge usage across
            # ALL runs so the cost-accounting reflects the real spend
            # — runs that completed successfully before the error
            # already burned tokens. (Copilot R1 PR#37: previously
            # we returned the errored result alone and dropped the
            # other runs' usage events.)
            #
            # Then override the merged usage's disposition / error
            # fields from the errored run so the persisted usage row
            # reflects the FAILURE outcome — without this override
            # the merged usage would silently inherit the first
            # successful run's disposition ("posted", empty error)
            # even though the returned ReviewResult is errored, and
            # failure-rate analytics would undercount.
            # (Copilot R2 PR#37.)
            usage_events = [r.usage for r in results if r.usage is not None]
            merged_usage = (
                _merge_usage_events(usage_events, request.request_id)
                if usage_events
                else None
            )
            if merged_usage is not None and first_errored.usage is not None:
                merged_usage.disposition = first_errored.usage.disposition
                merged_usage.error = first_errored.usage.error
                merged_usage.error_category = first_errored.usage.error_category
            elif merged_usage is not None:
                # Errored run had no usage event (some providers
                # return None on hard transport failure). Fall back
                # to the result-level error fields so the usage row
                # still reflects failure.
                merged_usage.disposition = first_errored.disposition
                merged_usage.error = first_errored.error
                merged_usage.error_category = first_errored.error_category
            return ReviewResult(
                request_id=request.request_id,
                summary=first_errored.summary,
                findings=[],
                disposition=first_errored.disposition,
                error=first_errored.error,
                error_category=first_errored.error_category,
                usage=merged_usage,
                backend=first_errored.backend,
                model=first_errored.model,
            )
        return _consolidate_consensus_results(
            results,
            min_count=min_count,
            base_request_id=request.request_id,
        )

    async def _run_evaluator_hot(
        self,
        consensus_result: ReviewResult,
        original_request: ReviewRequest,
        evaluator_spec: str,
    ) -> ReviewResult:
        """Filter ``consensus_result.findings`` through a second-pass evaluator.

        First-cut behavior of the ``evaluator_hot`` tier from
        ``fr_reviewer_cb081fa8``:

        - Parse ``evaluator_spec`` (``"<backend>:<model>"``); look up
          the backend in the agent's selector. Mismatch raises
          :class:`EvaluatorError`.
        - Build a new :class:`ReviewRequest` carrying the original
          diff as ``content`` and the candidate findings (JSON-dumped)
          embedded in ``instructions`` so the evaluator can reason
          about them in the same prompt-template the rest of the
          reviewer uses. No special evaluator schema — the evaluator
          returns a regular :class:`ReviewResult` whose ``findings``
          list is the survivors.
        - **Fail-open** on evaluator error / parse failure: if the
          evaluator returns an errored result, log a warning and
          return ``consensus_result`` unchanged. Conservative default —
          better to over-keep findings than have a flaky evaluator
          silently nuke real concerns. Escalation tier (which would
          fire on this path) is a follow-up FR.
        - Skip the call entirely when ``consensus_result`` is errored
          or carries zero findings: there's nothing to filter.
        - Usage merges across consensus + evaluator so cost-accounting
          captures total spend.
        """
        if consensus_result.error or not consensus_result.findings:
            return consensus_result

        backend, model = _parse_evaluator_spec(evaluator_spec)
        selector = self._ensure_selector()
        if backend not in selector.providers:
            raise EvaluatorError(
                f"evaluator_hot backend={backend!r} is not registered; "
                f"known backends: {sorted(selector.providers)}"
            )
        evaluator_provider = selector.providers[backend]

        # Compact JSON (no indent / minimal separators) — the
        # evaluator reads this as opaque data, not for humans.
        # Indent=2 was costing ~30% extra tokens per candidate
        # finding for zero benefit. (Copilot R4 PR#38.)
        findings_json = json.dumps(
            [f.to_dict() for f in consensus_result.findings],
            separators=(",", ":"),
        )
        evaluator_instructions = (
            "You are evaluating findings from a previous reviewer pass on the "
            "diff below. For each candidate finding, decide whether it "
            "represents a real, actionable concern, or a false positive "
            "(over-eager noise, restatement of the diff, mislabeled "
            "severity).\n\n"
            "Return ONLY the findings you judge as real, preserving each "
            "kept finding's fields (severity, title, body, path, line, "
            "category, suggestion) verbatim. Return an empty findings list "
            "if none are real.\n\n"
            "Candidate findings to evaluate:\n"
            f"{findings_json}"
        )
        if original_request.instructions:
            evaluator_instructions = (
                f"{original_request.instructions}\n\n{evaluator_instructions}"
            )

        eval_metadata = {
            **{
                k: v
                for k, v in original_request.metadata.items()
                # Strip the binary-questions flag along with the model: the
                # evaluator is a findings-filter call whose instructions say
                # "return ONLY the findings" — forwarding the flag would force
                # the verdicts-REQUIRED schema onto claude/codex evaluator
                # calls, so a model that (correctly) omits verdicts errors the
                # evaluator and it fails open, silently disabling FP filtering
                # for this mode/backend combination (codex PR B R3 P2).
                if k not in ("model", _METADATA_BINARY_QUESTIONS_KEY)
            },
            "model": model,
        }
        eval_request = ReviewRequest(
            kind=original_request.kind,
            content=original_request.content,
            instructions=evaluator_instructions,
            context=original_request.context,
            metadata=eval_metadata,
            request_id=f"{original_request.request_id}-eval",
        )

        eval_result = await evaluator_provider.review(eval_request)

        if eval_result.error:
            logger.warning(
                "reviewer.evaluator_hot: evaluator %s failed (%s); "
                "fail-open — keeping all %d consensus findings",
                evaluator_spec,
                eval_result.error,
                len(consensus_result.findings),
            )
            # The evaluator call already spent tokens before
            # erroring (parse failure on a real LLM response, not
            # a free no-op). Merge usage when identities match so
            # the persisted usage row reflects total compute spend;
            # mismatched identities log the lost spend so operators
            # can see the gap. (Copilot R4 PR#38.)
            consensus_usage = consensus_result.usage
            evaluator_usage = eval_result.usage
            if consensus_usage is not None and evaluator_usage is not None:
                if (
                    consensus_usage.backend == evaluator_usage.backend
                    and consensus_usage.model == evaluator_usage.model
                ):
                    merged_usage = _merge_usage_events(
                        [consensus_usage, evaluator_usage],
                        consensus_result.request_id,
                    )
                    merged_usage = dataclass_replace(
                        merged_usage,
                        duration_ms=(
                            consensus_usage.duration_ms
                            + evaluator_usage.duration_ms
                        ),
                    )
                    return dataclass_replace(consensus_result, usage=merged_usage)
                logger.warning(
                    "reviewer.evaluator_hot: not merging errored evaluator "
                    "usage into consensus usage because identity differs "
                    "(consensus=%s/%s, evaluator=%s/%s); evaluator spend "
                    "of input=%d output=%d not persisted to usage_summary",
                    consensus_usage.backend,
                    consensus_usage.model,
                    evaluator_usage.backend,
                    evaluator_usage.model,
                    evaluator_usage.input_tokens,
                    evaluator_usage.output_tokens,
                )
            return consensus_result

        # Evaluator succeeded — but DON'T trust eval_result.findings
        # blindly. Per Copilot R2 PR#38: the evaluator could hallucinate
        # a new finding (or rephrase a candidate enough that the
        # rewritten copy bypasses the consensus gate). Survivors must
        # be a strict subset of the candidate set, anchored by the
        # same ``_consensus_finding_key`` consensus uses for grouping.
        #
        # We also return the CANDIDATE finding objects verbatim
        # (rather than the evaluator's possibly-rewritten copies) so
        # the prompt's "preserve fields verbatim" instruction is
        # enforced structurally, not just by the model's compliance.
        candidate_by_key: dict[tuple[str, str, int, str], ReviewFinding] = {
            _consensus_finding_key(f): f for f in consensus_result.findings
        }
        survivors: list[ReviewFinding] = []
        seen_keys: set[tuple[str, str, int, str]] = set()
        hallucinated_titles: list[str] = []
        for ev_finding in eval_result.findings:
            key = _consensus_finding_key(ev_finding)
            if key in seen_keys:
                # Evaluator emitted the same key twice; the canonical
                # candidate is already in survivors. Drop silently —
                # idempotent under repeated emit.
                continue
            candidate = candidate_by_key.get(key)
            if candidate is not None:
                survivors.append(candidate)
                seen_keys.add(key)
            else:
                # Evaluator returned a finding whose anchor doesn't
                # match any candidate. Either a hallucination or
                # field-rewrite that drifted past the normalized
                # title threshold. Drop + log so operators can spot
                # rogue evaluator behavior.
                hallucinated_titles.append(ev_finding.title)

        if hallucinated_titles:
            logger.warning(
                "reviewer.evaluator_hot: dropped %d evaluator finding(s) "
                "not in candidate set (likely hallucination or "
                "field-rewrite): %s",
                len(hallucinated_titles),
                hallucinated_titles[:5],
            )

        # Usage merge is identity-aware (Copilot R1 PR#38): only merge
        # when consensus and evaluator share the same (backend, model);
        # otherwise the merged event would misattribute evaluator spend
        # to the consensus backend in usage_summary analytics. When
        # identities differ, the consensus usage is kept as the
        # canonical record and the evaluator spend is logged as a
        # warning so operators can see the lost-attribution event;
        # capturing both stages cleanly needs a usage-list refactor
        # which is a follow-up FR.
        consensus_usage = consensus_result.usage
        evaluator_usage = eval_result.usage
        if consensus_usage is not None and evaluator_usage is not None:
            if (
                consensus_usage.backend == evaluator_usage.backend
                and consensus_usage.model == evaluator_usage.model
            ):
                merged_usage = _merge_usage_events(
                    [consensus_usage, evaluator_usage],
                    consensus_result.request_id,
                )
                # Override duration_ms specifically for this call site:
                # _merge_usage_events takes max(durations) because
                # consensus runs are PARALLEL (concurrent wall-clock),
                # but consensus + evaluator are SEQUENTIAL stages —
                # the wall-clock is the sum, not the max. (Copilot R2
                # PR#38.)
                merged_usage = dataclass_replace(
                    merged_usage,
                    duration_ms=(
                        consensus_usage.duration_ms
                        + evaluator_usage.duration_ms
                    ),
                )
            else:
                logger.warning(
                    "reviewer.evaluator_hot: not merging evaluator usage into "
                    "consensus usage because identity differs "
                    "(consensus=%s/%s, evaluator=%s/%s); evaluator spend "
                    "of input=%d output=%d not persisted to usage_summary",
                    consensus_usage.backend,
                    consensus_usage.model,
                    evaluator_usage.backend,
                    evaluator_usage.model,
                    evaluator_usage.input_tokens,
                    evaluator_usage.output_tokens,
                )
                merged_usage = consensus_usage
        else:
            merged_usage = consensus_usage or evaluator_usage

        return ReviewResult(
            request_id=consensus_result.request_id,
            # Prefer the evaluator's summary when non-empty: the
            # evaluator just filtered the findings list, so its
            # summary describes the post-filter state. Falling back
            # to the consensus summary keeps behavior unchanged for
            # evaluators that don't write a summary. (Copilot R1
            # PR#38: previously the consensus summary stuck around
            # even when it referenced findings the evaluator just
            # dropped.)
            summary=eval_result.summary or consensus_result.summary,
            findings=survivors,
            # Preserve the reviewed result's per-dimension verdicts
            # (fr_khonliang-reviewer_a585ea3d, codex PR B review P2). The
            # evaluator filters *findings*, not verdicts — the verdicts
            # describe the diff as reviewed, so they carry through unchanged.
            # This is a single-result path (one ReviewResult in, one out), so
            # the source is unambiguous; the consensus (N-in) path is a
            # separate follow-up (see PR C — cross-run verdict reconciliation).
            verdicts=consensus_result.verdicts,
            disposition=consensus_result.disposition,
            error="",
            error_category="",
            usage=merged_usage,
            backend=consensus_result.backend,
            model=consensus_result.model,
        )

    async def _run_verdict_probe(
        self,
        primary: ReviewResult,
        request: ReviewRequest,
        probe_spec: str,
    ) -> dict[str, str] | None:
        """Run a second (probe) pass and persist per-question disagreements.

        Cross-model disagreement capture from
        ``fr_khonliang-reviewer_a585ea3d`` PR C: re-run the SAME
        binary-questions request on the caller-named probe provider (the
        explicit "escalated pass" — the agent has no implicit escalation
        mechanism) and record, per dimension, where the two models' yes/no
        answers diverge. The record feeds the (follow-up FR) prompt-rule
        tuning loop: "which specific questions does the local model get
        wrong vs a stronger model".

        Contract:

        - **Advisory.** ``primary`` is read, never modified. Store-mode
          persistence failures return a typed probe diagnostic;
          legacy bus-mode write failures only log a warning.
        - Probe provider errors and INCOMPLETE verdict sets on either side log
          a warning and skip capture — an incomplete set cannot be compared
          reliably. Completeness is checked explicitly via
          :func:`validate_verdict_coverage` on BOTH sides — the enforcing
          providers already error on incomplete coverage, but a
          non-enforcing / future provider could return a subset without
          setting ``error``, and that subset must not persist as a
          seemingly-valid record (codex PR C R1 P2).
        - **The artifact is written even when the models fully agree.**
          Agreement rate is signal too: the tuning loop needs the
          denominator (how often does the local model already match the
          probe?) to know whether a rule change helped, not just the
          disagreeing numerator.
        - Probe spend IS recorded to the usage store (own ``-probe``
          request id) — the pass costs real compute even when capture is
          skipped.
        """
        if primary.error:
            # Validation guarantees binary mode was requested, but the
            # primary may still have errored. Nothing to compare.
            logger.warning(
                "reviewer.verdict_probe: primary result errored (%s); "
                "skipping probe pass",
                primary.error,
            )
            return
        primary_coverage = validate_verdict_coverage(primary.verdicts)
        if primary_coverage is not None:
            # Incomplete primary verdicts (a non-enforcing provider can
            # return a subset — or none — without setting ``error``). Skip
            # BEFORE spending the probe call: a partial comparison would be
            # persisted as a seemingly-valid record and poison the tuning
            # corpus (codex PR C R1 P2).
            logger.warning(
                "reviewer.verdict_probe: primary verdicts incomplete (%s); "
                "skipping probe pass",
                primary_coverage,
            )
            return

        backend, model = _parse_verdict_probe_spec(probe_spec)
        # ``model=None`` (bare-backend spec) takes the selector's
        # default-model resolution, mirroring how an unpinned review
        # resolves; an explicit model is passed through verbatim.
        probe_provider, probe_model = self._ensure_selector().select(
            backend=backend, model=model
        )

        # Metadata carry, following ``_run_evaluator_hot``'s ``eval_metadata``
        # pattern but with a wider strip set (codex PR C R2 P2): the probe
        # usually runs on a DIFFERENT backend, so backend-specific tuning
        # knobs the caller set for the primary provider must not leak into
        # it — ``num_ctx`` and ``format`` are Ollama-only (a ``format`` set
        # alongside a Claude primary would unexpectedly force Ollama's
        # grammar-constrained path on an Ollama probe, failing or skewing
        # the probe for reasons unrelated to model disagreement). The probe
        # provider applies its own defaults instead. The reserved
        # ``_khonliang_*`` keys (repo prompts, example format, region sweep)
        # describe the REVIEW, are safe on every backend, and keep the two
        # prompts maximally comparable, so they carry through. Unlike the
        # evaluator, the binary-questions flag is kept ON: the probe must
        # answer the same verdict questions, and PR B's coverage enforcement
        # on the probe result is exactly what makes the comparison
        # trustworthy.
        probe_metadata = {
            **{
                k: v
                for k, v in request.metadata.items()
                if k not in ("model", "num_ctx", "format")
            },
            _METADATA_BINARY_QUESTIONS_KEY: True,
            "model": probe_model,
        }
        probe_request = ReviewRequest(
            kind=request.kind,
            content=request.content,
            instructions=request.instructions,
            context=request.context,
            metadata=probe_metadata,
            request_id=f"{request.request_id}-probe",
        )

        try:
            probe_result = await probe_provider.review(probe_request)
        except Exception as exc:  # provider raised instead of erroring
            logger.warning(
                "reviewer.verdict_probe: probe provider %s raised (%s); "
                "fail-open — skipping disagreement capture",
                probe_spec,
                exc,
            )
            return
        # Record probe spend regardless of outcome — an errored probe
        # (e.g. a parse failure on a real LLM response) still burned
        # compute. ``_record_usage`` is itself fully fail-safe.
        await self._record_usage(probe_result)

        if probe_result.error:
            logger.warning(
                "reviewer.verdict_probe: probe %s failed (%s); fail-open — "
                "skipping disagreement capture",
                probe_spec,
                probe_result.error,
            )
            return
        probe_coverage = validate_verdict_coverage(probe_result.verdicts)
        if probe_coverage is not None:
            # Same completeness contract as the primary side: enforcing
            # providers error on incomplete coverage (and are caught by the
            # ``probe_result.error`` gate above), but a non-enforcing /
            # future provider could hand back a subset without an error. A
            # partial comparison must skip, not persist (codex PR C R1 P2).
            logger.warning(
                "reviewer.verdict_probe: probe %s verdicts incomplete (%s); "
                "skipping disagreement capture",
                probe_spec,
                probe_coverage,
            )
            return

        # Per-dimension comparison. Both sides just passed
        # ``validate_verdict_coverage``, so each carries every templated
        # dimension exactly once; iterate the canonical dimension order so
        # the persisted ``disagreements`` list is stably ordered across
        # runs, and ``total_questions`` is always the full template size.
        local_by_dim: dict[str, Verdict] = {
            v.dimension: v for v in primary.verdicts
        }
        probe_by_dim: dict[str, Verdict] = {
            v.dimension: v for v in probe_result.verdicts
        }

        agreements = 0
        disagreements: list[dict[str, Any]] = []
        for dimension, _question in BINARY_QUESTION_DIMENSIONS:
            local_v = local_by_dim[dimension]
            probe_v = probe_by_dim[dimension]
            if local_v.answer == probe_v.answer:
                agreements += 1
                continue
            disagreements.append(
                {
                    "dimension": dimension,
                    # The templated question as the local pass phrased it —
                    # both passes receive the same template, so one copy
                    # suffices for the tuning loop.
                    "question": local_v.question,
                    "local_answer": local_v.answer,
                    "probe_answer": probe_v.answer,
                    "local_explanation": local_v.explanation,
                    "probe_explanation": probe_v.explanation,
                }
            )

        payload = {
            "request_id": primary.request_id,
            "local": {"backend": primary.backend, "model": primary.model},
            "probe": {
                "backend": probe_result.backend,
                "model": probe_result.model,
            },
            "total_questions": agreements + len(disagreements),
            "agreements": agreements,
            "disagreements": disagreements,
        }
        # Same store shape as ``_persist_review``; the metadata mirrors its
        # filterable fields (``review_kind`` plus identity keys) so the
        # tuning loop can query e.g. "all disagreement records for
        # local_model=X" via ``artifact_list`` metadata filters.
        create_args = {
            "kind": _VERDICT_DISAGREEMENT_KIND,
            "title": f"verdict-disagreement:{primary.request_id}"[:200],
            "content": json.dumps(payload, indent=2, sort_keys=True),
            "content_type": "application/json",
            "producer": self.agent_id,
            "metadata": {
                "review_kind": request.kind,
                "request_id": primary.request_id,
                "local_backend": primary.backend,
                "local_model": primary.model,
                "probe_backend": probe_result.backend,
                "probe_model": probe_result.model,
            },
        }
        store = self._artifact_store
        if store is not None:
            from khonliang_bus.store_client import StoreError

            try:
                await store.artifact_create(
                    **create_args, hold=self._artifact_hold(_DISAGREEMENT_HOLD_PURPOSE),
                )
            except StoreError as exc:
                return _store_error("persisting verdict disagreement", exc)
            return
        try:
            resp = await self._store_request("artifact_create", create_args)
        except Exception as exc:  # bus unreachable / transport error
            logger.warning(
                "reviewer.verdict_probe: disagreement persistence skipped "
                "(store unreachable): %s",
                exc,
            )
            return
        if not isinstance(resp, dict) or "error" in resp:
            logger.warning(
                "reviewer.verdict_probe: disagreement persistence failed: %s",
                resp,
            )

    def _severity_floor_override(
        self, args: dict[str, Any], cfg: RepoConfig | None
    ) -> str | None:
        """Resolve an *explicit* severity_floor override, or ``None``.

        Returns the floor the caller or repo config explicitly set, so the
        handler can distinguish "explicitly pinned" from "unset" and let
        the rule-table audience floor (e.g. ``github_comment`` →
        ``comment``) apply when nothing was pinned. Precedence:

        1. Skill-arg ``severity_floor`` (non-empty string) — **strict**.
           A bad value here is a caller bug; raise
           :class:`SeverityFloorError` so the review fails fast with a
           message the caller can act on.
        2. ``review.severity_floor`` / ``checks.severity_floor`` in
           ``.reviewer/config.yaml`` — **lenient**. Only consulted when
           the caller passes a pre-loaded :class:`RepoConfig` (obtained
           via :func:`_load_repo_config_from_context`). A bad value in
           YAML shouldn't nuke every review for that repo — log a
           warning naming the offending value and fall through (``None``).
           Reviewing is more important than config-layer correctness.
        3. ``None`` — neither set. The handler then uses the rule-table
           audience floor (default audiences carry ``"nit"`` = no filter).

        Rationale for asymmetric validation: the skill-arg path is a
        programmatic caller (another agent, a test, an orchestrator) —
        strict failure is the correct feedback channel. The config-layer
        path is a human-edited YAML file on a repo; a typo there
        shouldn't silently wedge CI.

        Note: ``cfg`` is threaded in (rather than re-loaded here) so that
        ``handle_review_text`` loads the config exactly once per review
        and shares it with :func:`_resolve_example_format_from_config`.
        """
        arg_value = args.get("severity_floor")
        if isinstance(arg_value, str) and arg_value:
            return _validate_severity_floor(arg_value, source="skill arg")

        config_value = _resolve_repo_severity_floor(cfg)
        if isinstance(config_value, str) and config_value:
            try:
                return _validate_severity_floor(
                    config_value, source=".reviewer/config.yaml"
                )
            except SeverityFloorError as exc:
                # RepoConfig.severity_floor reads review.severity_floor
                # first, falling back to checks.severity_floor — the
                # warning names the resolved key generically so operators
                # aren't misled about which key actually carried the bad
                # value. Fall through to None so the rule-table floor (or
                # default) applies instead of the bad config value.
                logger.warning(
                    "reviewer: ignoring invalid .reviewer/config.yaml "
                    "severity_floor=%r (checked review.severity_floor "
                    "and checks.severity_floor); falling back to the "
                    "audience/default floor (%s)",
                    config_value,
                    exc,
                )
                return None

        return None

    @handler("review_diff")
    async def handle_review_diff(self, args: dict[str, Any]) -> dict[str, Any]:
        # Accept ``diff`` (canonical), ``content`` (alias), or
        # ``staging_handle`` (out-of-context byte handoff per
        # fr_reviewer_800e851d / fr_khonliang-bus-lib_520ce3bf).
        # ``staging_handle`` is mutually exclusive with the inline args;
        # the resolver returns the error envelope when violated.
        diff, payload_error = _resolve_payload_or_staging(args, prefer="diff")
        if payload_error is not None:
            return payload_error
        forwarded = {
            k: v
            for k, v in args.items()
            if k not in {"diff", "kind", "content", "staging_handle"}
        }
        forwarded["kind"] = "pr_diff"
        forwarded["content"] = diff
        return await self.handle_review_text(forwarded)

    async def _review_pr_artifacts(
        self,
        repo: str,
        pr_number: int,
        metadata: Any,
        artifact_paths: list[str],
        args: dict[str, Any],
        evidence: PRReviewEvidence | None,
    ) -> dict[str, Any]:
        """Review each changed artifact/spec file (full doc, spec rubric) and
        aggregate into one review_result for the shared GitHub post path.

        Fetch each full document at the same head used for the diff. Return
        per-file outcomes with provider identity when known. Retain findings
        from completed passes, but a failed pass makes the review unpostable.
        """
        github = self._ensure_github_client()
        all_findings: list[dict[str, Any]] = []
        summaries: list[str] = []
        file_reviews: list[dict[str, Any]] = []
        for path in artifact_paths:
            entry: dict[str, Any] = {"path": path, "backend": "", "model": ""}
            file_reviews.append(entry)
            try:
                content = await github.get_file_content(
                    repo, path, metadata.head_sha
                )
            except GithubClientError as exc:
                entry.update(
                    status="failed",
                    error=f"could not fetch file: {exc}",
                    error_category="github_fetch_failed",
                )
                continue
            try:
                if evidence is not None and (
                    "\ufffd" in content or content.startswith("version https://git-lfs.github.com/spec/v1")
                ):
                    evidence.add("artifact_content_unverified")
                artifact_args = {
                    "kind": "spec",
                    "project": repo,
                    "content": content,
                    "persist": False,
                    "metadata": {
                        "repo": repo,
                        "pr_number": pr_number,
                        "path": path,
                        "base_sha": metadata.base_sha,
                        "head_sha": metadata.head_sha,
                    },
                    "backend": args.get("backend") or "",
                    "model": args.get("model"),
                }
                if evidence is None:
                    sub = await self.handle_review_artifact(artifact_args)
                else:
                    sub = await self._review_artifact(
                        artifact_args, evidence=evidence, unit=f"spec:{path}",
                    )
                    if sub.get("disposition") == "advisory":
                        return sub
            except Exception as exc:
                entry.update(
                    status="failed",
                    error=f"artifact review raised: {exc}",
                    error_category="artifact_review_exception",
                )
                continue
            if not isinstance(sub, dict):
                entry.update(
                    status="failed",
                    error="artifact review returned an invalid result",
                    error_category="artifact_review_failed",
                )
                continue
            entry.update(backend=sub.get("backend", ""), model=sub.get("model", ""))
            if sub.get("error") or sub.get("disposition") != "posted":
                entry.update(
                    status="failed",
                    error=sub.get("error") or "artifact review did not complete",
                    error_category=sub.get("error_category") or "artifact_review_failed",
                )
                continue
            entry["status"] = "reviewed"
            for finding in sub.get("findings", []):
                f = dict(finding)
                f["title"] = f"[{path}] {f.get('title', '')}".strip()
                all_findings.append(f)
            sub_summary = str(sub.get("summary") or "").strip()
            if sub_summary:
                summaries.append(f"{path}: {sub_summary}")
        failed_count = sum(entry["status"] == "failed" for entry in file_reviews)
        error = (
            f"Artifact review failed for {failed_count} of {len(file_reviews)} files."
            if failed_count else ""
        )
        provider = next((entry for entry in file_reviews if entry["backend"]), {})
        return {
            "summary": " | ".join(summaries) or error or "Artifact review — no findings.",
            "findings": all_findings,
            "disposition": "errored" if error else "posted",
            "error": error,
            "error_category": "artifact_review_failed" if error else "",
            "backend": provider.get("backend", ""),
            "model": provider.get("model", ""),
            "artifact_reviews": file_reviews,
        }

    @handler("review_pr")
    async def handle_review_pr(self, args: dict[str, Any]) -> dict[str, Any]:
        """End-to-end: fetch PR, review via review_text, post back to GitHub.

        Snapshot base and head before fetching content, and refuse to post if
        either revision changes or any required artifact review fails.

        ``event`` defaults to ``"COMMENT"`` — the only event the reviewer
        agent is allowed to use autonomously. ``APPROVE`` is rejected at
        the validation step (approval authority stays human per FR).
        ``REQUEST_CHANGES`` / ``PENDING`` are still accepted for operator
        tooling + human-in-the-loop scenarios.
        """
        repo = str(args.get("repo") or "").strip()
        if not repo:
            return {"error": "repo is required (owner/name form)"}
        pr_raw = args.get("pr_number")
        # Reject bool explicitly — bool subclasses int, so `int(True)` silently
        # becomes PR #1 and `int(False)` becomes 0. Both are wrong and need to
        # surface as errors rather than targeting the wrong PR.
        if isinstance(pr_raw, bool):
            return {"error": "pr_number must be an integer, not a boolean"}
        try:
            pr_number = int(pr_raw)
        except (TypeError, ValueError):
            return {"error": "pr_number is required and must be an integer"}
        if pr_number <= 0:
            return {"error": "pr_number must be positive"}

        dry_run_raw = args.get("dry_run", False)
        # Strict bool: `bool(val)` would accept any truthy value including the
        # string "false", which would unexpectedly skip posting. Force a real
        # boolean so operator typos / YAML-to-JSON mishaps fail loudly.
        if not isinstance(dry_run_raw, bool):
            return {
                "error": (
                    f"dry_run must be a boolean, got {type(dry_run_raw).__name__}"
                )
            }
        dry_run = dry_run_raw
        event_raw = str(args.get("event") or "COMMENT").strip().upper()
        if event_raw not in _VALID_REVIEW_EVENTS:
            return {
                "error": (
                    "event must be one of "
                    f"{sorted(_VALID_REVIEW_EVENTS)}; got {event_raw!r}"
                )
            }
        event = event_raw

        # Validate ``scoring_mode`` eagerly (fr_khonliang-reviewer_a585ea3d
        # PR C). The value is forwarded to the diff-pipeline review_text call
        # below, which validates it too — but a docs-only PR never reaches
        # that call (the artifact pipeline doesn't take scoring_mode), and a
        # bogus value must fail loudly on EVERY routing shape rather than
        # silently no-op on one of them.
        try:
            _resolve_scoring_mode(args.get("scoring_mode"))
        except ScoringModeError as exc:
            return {"error": str(exc)}

        github = self._ensure_github_client()
        try:
            metadata = await github.get_pr_metadata(repo, pr_number)
            if not metadata.base_sha or not metadata.head_sha:
                raise GithubClientError("PR metadata is missing its base or head SHA")
            snapshot = {"base_sha": metadata.base_sha, "head_sha": metadata.head_sha}
            diff = await github.get_pr_diff(repo, **snapshot)
        except GithubClientError as exc:
            return {"error": f"github fetch failed: {exc}"}

        app = self._github_app
        evidence = None
        reason_codes = {} if app is not None else {"no_receipt_issuer": None}
        try:
            comparison = await github.get_pr_comparison(repo, **snapshot)
        except GithubClientError as exc:
            logger.warning("reviewer.pr: lineage unavailable: %s", exc)
            comparison = None
            reason_codes["need_lineage"] = None
        digest, authors = authorship(comparison.messages) if comparison else ("", ())

        if app is not None:
            evidence = PRReviewEvidence(self._independence_policy(), authors, reason_codes)
            if evidence.policy is None:
                evidence.add("no_independence_policy")
            if comparison is not None and not comparison.covers_diff(diff):
                evidence.add("diff_coverage_unverified")
            if args.get("instructions"):
                evidence.add("custom_instructions")
            if dry_run:
                evidence.add("dry_run")

        # Per-file routing (fr_reviewer_19c871ab + fr_reviewer_f6afdca9):
        # artifact/spec files (specs/*.md) go through the artifact-review
        # pipeline (full document + spec rubric); code files go through the
        # diff pipeline. Three shapes:
        #   - docs-only  → every file is artifact → artifact pipeline only
        #   - code-only  → no artifact files     → diff pipeline only (today)
        #   - mixed      → both → code-only diff via diff pipeline + each spec
        #                  via artifact pipeline, results merged
        changed_paths = _diff_changed_paths(diff)
        artifact_paths = [p for p in changed_paths if _is_artifact_pr_file(p)]
        expected_units = len(artifact_paths)
        if changed_paths and len(artifact_paths) == len(changed_paths):
            review_result = await self._review_pr_artifacts(
                repo, pr_number, metadata, artifact_paths, args, evidence,
            )
        else:
            # Code review over the diff — with artifact-file sections removed
            # in the mixed case so spec hunks aren't double-reviewed (they go
            # to the artifact pipeline below).
            code_diff = (
                _split_diff_excluding(diff, set(artifact_paths))
                if artifact_paths
                else diff
            )
            code_result: dict[str, Any] | None = None
            if code_diff.strip():
                expected_units += 1
                # Feed the diff into review_text via the shared path so
                # selector, rule table, severity_floor, and usage recording all
                # run exactly once, regardless of which entry skill was called.
                review_args: dict[str, Any] = {
                    "kind": "pr_diff",
                    "content": code_diff,
                    "instructions": str(args.get("instructions") or ""),
                    "context": {"pr": metadata.to_dict()},
                    "backend": args.get("backend") or "",
                    # Forward ``model`` verbatim so handle_review_text's empty-
                    # string-vs-None distinction reaches the selector.
                    "model": args.get("model"),
                    "metadata": {"repo": repo, "pr_number": pr_number},
                    # review_pr fetches via API (no local clone), so the
                    # ``.reviewer/config.yaml`` layer can't activate here.
                    "severity_floor": args.get("severity_floor") or "",
                    # scoring_mode forwards to the diff review pass
                    # (fr_khonliang-reviewer_a585ea3d PR C — deferred from
                    # PR B); review_text validates the value and returns
                    # the structured error on an unknown mode.
                    "scoring_mode": args.get("scoring_mode") or "",
                }
                if evidence is None:
                    code_result = await self.handle_review_text(review_args)
                else:
                    code_result = await self._review_text(
                        review_args, evidence=evidence, unit="diff",
                    )
                if code_result.get("disposition") != "posted" or code_result.get("error"):
                    if code_result.get("disposition") != "advisory":
                        reason_codes["incomplete_review"] = None
                    return {**code_result, "pr": metadata.to_dict(), "reason_codes": list(reason_codes)}
            if artifact_paths:
                artifact_result = await self._review_pr_artifacts(
                    repo, pr_number, metadata, artifact_paths, args, evidence,
                )
                if artifact_result.get("disposition") == "advisory":
                    return {**artifact_result, "pr": metadata.to_dict(), "reason_codes": list(reason_codes)}
                parts = [code_result, artifact_result] if code_result else [artifact_result]
                review_result = _merge_review_results(*parts)
            else:
                review_result = code_result or {
                    "summary": "No changes to review.",
                    "findings": [],
                    "disposition": "posted",
                    "error": "",
                }
        if review_result.get("error") or review_result.get("disposition") != "posted":
            if review_result.get("disposition") != "advisory":
                reason_codes["incomplete_review"] = None
            return {**review_result, "pr": metadata.to_dict(), "reason_codes": list(reason_codes)}

        receipt = None
        if evidence is not None and comparison is not None:
            receipt = evidence.receipt(
                request_id=_generate_request_id(),
                repo_id=metadata.repo_id, pr_number=pr_number,
                head_sha=metadata.head_sha, base_sha=metadata.base_sha,
                merge_base_sha=comparison.merge_base_sha,
                digest=digest, expected=expected_units,
            )

        posted_body, posted_comments = _format_for_github(review_result)
        # The rendered prose is model-controlled; never post an embedded
        # marker supplied by the model, even through the advisory client.
        posted_body = posted_body.replace("khonliang-review-receipt", "khonliang-review&#45;receipt")
        receipt_block = ""
        if receipt is not None:
            # Append the only runtime-generated block.
            receipt_block = receipt.to_block()
            posted_body += f"\n\n{receipt_block}"
            event = "COMMENT"

        if dry_run:
            return {
                **review_result,
                "disposition": "dry_run",
                "pr": metadata.to_dict(),
                "reason_codes": list(reason_codes),
                "github": {
                    "dry_run": True,
                    "body": posted_body,
                    "comments": posted_comments,
                    "event": event,
                },
            }

        try:
            current = await github.get_pr_metadata(repo, pr_number)
        except GithubClientError as exc:
            return {
                **review_result,
                "pr": metadata.to_dict(),
                "disposition": "errored",
                "reason_codes": [*reason_codes, "revision_check_failed"],
                "error": f"github revision check failed: {exc}",
            }
        if (current.base_sha, current.head_sha, current.repo_id) != (
            metadata.base_sha, metadata.head_sha, metadata.repo_id,
        ):
            return {
                **review_result,
                "pr": metadata.to_dict(),
                "disposition": "stale",
                "reason_codes": [*reason_codes, "stale_pr_revision"],
                "error_category": "stale_pr_revision",
                "error": "PR base or head changed during review; review was not posted",
            }

        submitter = app if receipt is not None else github
        try:
            submitted = await submitter.submit_review(
                repo,
                pr_number,
                body=posted_body,
                comments=posted_comments,
                event=event,
                commit_sha=metadata.head_sha,
            )
            if receipt is not None and (
                submitted.id <= 0 or submitted.state != "COMMENTED"
                or submitted.commit_id != metadata.head_sha or not submitted.submitted_at
                or receipt_block not in submitted.body
            ):
                raise GithubClientError("GitHub did not confirm a submitted review at the pinned head")
        except GithubClientError as exc:
            return {
                **review_result,
                "pr": metadata.to_dict(),
                "disposition": "errored",
                "reason_codes": [*reason_codes, "github_post_failed"],
                "error": f"github post failed: {exc}",
            }

        github_review = submitted.to_dict()
        if receipt is not None:
            github_review.pop("body", None)
        return {
            **review_result,
            "pr": metadata.to_dict(),
            "reason_codes": list(reason_codes),
            **({"receipt": {
                "review_id": submitted.id,
                "disposition": receipt.disposition,
                "policy_id": receipt.policy_id,
            }} if receipt is not None else {}),
            "github": {
                "dry_run": False,
                "review": github_review,
                "inline_comments_posted": len(posted_comments),
                "event": event,
            },
        }

    async def _store_request(
        self, operation: str, op_args: dict[str, Any]
    ) -> dict[str, Any]:
        """Single store-agent skill call via the bus, unwrapped to the payload.

        Raises whatever ``self.request`` raises when the bus is unreachable;
        callers wrap it so persistence/ingestion failures stay non-fatal.
        """
        resp = await self.request(
            agent_type="store", operation=operation, args=op_args
        )
        return _unwrap(resp)

    def _artifact_hold(self, purpose: str) -> ArtifactHoldSpec:
        return {"holder": f"{self.agent_id}:{purpose}", "reason": purpose}

    async def _backfill_artifact_holds(
        self, store: StoreClient, artifact_ids: typing.Iterable[str],
    ) -> dict[str, Any]:
        """Hold IDs from the operator's complete migration manifest."""
        from khonliang_bus.store_client import StoreError, StoreInvalid

        held = 0
        failures: list[dict[str, str]] = []
        for artifact_id in dict.fromkeys(artifact_ids):
            try:
                kind = (await store.artifact_metadata(artifact_id)).get("kind")
                if kind == _REVIEW_ARTIFACT_KIND:
                    purpose = _REVIEW_HOLD_PURPOSE
                elif kind == _VERDICT_DISAGREEMENT_KIND:
                    purpose = _DISAGREEMENT_HOLD_PURPOSE
                else:
                    raise StoreInvalid(f"not a reviewer history artifact (kind {kind!r})")
                await store.artifact_hold(artifact_id, **self._artifact_hold(purpose))
                held += 1
            except StoreError as exc:
                failures.append({"artifact_id": artifact_id, **_store_error("backfill hold", exc)})
        return {"held": held, "failures": failures}

    async def _read_store_artifact(
        self, store: StoreClient, artifact_id: str,
    ) -> tuple[str, ArtifactMetadata]:
        """Assemble character windows and verify the original UTF-8 bytes."""
        parts: list[str] = []
        offset = byte_count = 0
        digest = hashlib.sha256()
        metadata: ArtifactMetadata | None = None
        while True:
            page = await store.artifact_get(
                artifact_id, offset=offset, max_chars=_STORE_READ_PAGE_CHARS,
            )
            meta, text, truncated = page["artifact"], page["text"], page["truncated"]
            if (
                not isinstance(meta, dict) or meta.get("id") != artifact_id
                or not isinstance(text, str) or len(text) > _STORE_READ_PAGE_CHARS
                or not isinstance(truncated, bool)
                or type(meta.get("size_bytes")) is not int
                or not isinstance(meta.get("sha256"), str)
            ):
                raise _ArtifactReadIncomplete("invalid Store page")
            if metadata is None:
                metadata = meta
            elif (meta["size_bytes"], meta["sha256"]) != (
                metadata["size_bytes"], metadata["sha256"],
            ):
                raise _ArtifactReadIncomplete("artifact changed during the read")

            try:
                chunk = text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise _ArtifactReadIncomplete("Store page is not valid UTF-8 text") from exc
            byte_count += len(chunk)
            if byte_count > metadata["size_bytes"] or (
                truncated and (not text or byte_count == metadata["size_bytes"])
            ):
                raise _ArtifactReadIncomplete("invalid Store window length or continuation")
            digest.update(chunk)
            parts.append(text)
            if not truncated:
                if byte_count != metadata["size_bytes"] or digest.hexdigest() != metadata["sha256"]:
                    raise _ArtifactReadIncomplete("body does not match Store size and digest")
                return "".join(parts), metadata
            offset += len(text)

    async def _fetch_artifact_body(
        self, artifact_id: str
    ) -> tuple[str | None, dict | None]:
        """Fetch the source for ``artifact_id`` ingestion."""
        store = self._artifact_store
        if store is not None:
            from khonliang_bus.store_client import StoreError

            try:
                text, _ = await self._read_store_artifact(store, artifact_id)
            except (StoreError, _ArtifactReadIncomplete) as exc:
                error = (
                    _store_error(f"fetching artifact {artifact_id!r}", exc)
                    if isinstance(exc, StoreError)
                    else {"error": str(exc), "error_category": "artifact_read_incomplete"}
                )
                return None, {
                    **error, "artifact_id": artifact_id,
                    "coverage": "incomplete", "disposition": "errored",
                }
            if not text.strip():
                return None, {"error": f"artifact {artifact_id!r} has no text body"}
            return text, None

        try:
            resp = await self._store_request(
                "artifact_get",
                {"id": artifact_id, "offset": 0, "max_chars": _ARTIFACT_GET_MAX_CHARS},
            )
        except Exception as exc:  # bus unreachable / transport error
            return None, {
                "error": f"artifact_id {artifact_id!r} fetch failed: {exc}",
                "error_category": "store_unreachable",
            }
        if not isinstance(resp, dict) or "error" in resp:
            detail = resp.get("error") if isinstance(resp, dict) else "bad store response"
            return None, {"error": f"artifact_id {artifact_id!r} not retrievable: {detail}"}
        if resp.get("truncated") is True:
            return None, {
                "artifact_id": artifact_id,
                "coverage": "incomplete",
                "disposition": "errored",
                "error_category": "artifact_truncated",
                "error": f"artifact {artifact_id!r} exceeds the review window; no review ran",
            }
        text = resp.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, {"error": f"artifact {artifact_id!r} has no text body"}
        return text, None

    async def _persist_review(
        self,
        result: dict[str, Any],
        *,
        kind: str,
        project: str,
        provenance: dict[str, str],
    ) -> dict[str, Any]:
        """Return the held review ID or a persistence diagnostic in Store mode."""
        store = self._artifact_store
        try:
            anchor = next(iter(provenance.values()), project)
            create_args = {
                "kind": _REVIEW_ARTIFACT_KIND,
                "title": f"review:{kind}:{anchor}"[:200],
                "content": json.dumps(result, indent=2, sort_keys=True),
                "content_type": "application/json",
                "producer": self.agent_id,
                "metadata": {"review_kind": kind, "project": project, **provenance},
            }
            if store is not None:
                from khonliang_bus.store_client import StoreError

                try:
                    created = await store.artifact_create(
                        **create_args, hold=self._artifact_hold(_REVIEW_HOLD_PURPOSE),
                    )
                except StoreError as exc:
                    return {"persistence_error": _store_error("persisting review history", exc)}
                return {"review_artifact_id": created["id"]}
            resp = await self._store_request("artifact_create", create_args)
        except Exception as exc:  # bus unreachable / transport error
            if store is not None:
                raise
            logger.warning(
                "review_artifact persistence skipped (store unreachable): %s", exc
            )
            return {}
        if not isinstance(resp, dict) or "error" in resp:
            logger.warning("review_artifact persistence failed: %s", resp)
            return {}
        artifact_id = resp.get("id") or (resp.get("artifact") or {}).get("id")
        return {"review_artifact_id": artifact_id} if artifact_id else {}

    async def _cross_reference_frs(
        self, related_fr_ids: list[str]
    ) -> list[dict[str, Any]]:
        """Deterministic cross-reference findings for referenced FR ids.

        Fetches each FR from the developer agent and flags structural
        problems an LLM rubric can't see reliably: a referenced FR that
        doesn't exist (dangling reference) or is ``archived`` (an abandoned FR
        clustered into an active artifact). ``completed`` / ``merged`` are
        healthy terminal states and are NOT flagged. Best-effort — if the
        developer agent is unreachable the whole pass is skipped (returns
        ``[]``), never failing the review. Findings are ``concern``-severity,
        ``section``-anchored to ``§References``.
        """
        findings: list[dict[str, Any]] = []
        for fr_id in related_fr_ids:
            try:
                resp = await self.request(
                    agent_type="developer",
                    operation="get_fr_local",
                    args={"fr_id": fr_id},
                )
            except Exception as exc:  # developer unreachable / transport error
                logger.warning(
                    "cross-reference skipped (developer unreachable): %s", exc
                )
                return []
            fr = _unwrap(resp)
            if not isinstance(fr, dict):
                logger.warning(
                    "cross-reference: unexpected response for %s; skipping", fr_id
                )
                continue
            err = fr.get("error")
            if err:
                # Only a genuine "not found" is a dangling reference. Other
                # errors (transient / transport) must NOT become false-positive
                # findings — skip and log instead.
                if "not found" not in str(err).lower():
                    logger.warning(
                        "cross-reference: developer error for %s (%s); skipping",
                        fr_id,
                        err,
                    )
                    continue
                findings.append(
                    {
                        "severity": "concern",
                        "title": f"Referenced FR {fr_id} not found",
                        "body": (
                            f"This artifact references {fr_id!r}, which does not "
                            "exist in the developer FR store — a dangling reference."
                        ),
                        "category": "cross-reference",
                        "path": None,
                        "line": None,
                        "section": "§References",
                        "suggestion": None,
                    }
                )
                continue
            if str(fr.get("status") or "") == "archived":
                findings.append(
                    {
                        "severity": "concern",
                        "title": f"Referenced FR {fr_id} is archived",
                        "body": (
                            f"{fr_id!r} is archived (abandoned), but this artifact "
                            "clusters/depends on it. Drop the reference or revive "
                            "the FR."
                        ),
                        "category": "cross-reference",
                        "path": None,
                        "line": None,
                        "section": "§References",
                        "suggestion": None,
                    }
                )
        return findings

    async def _milestone_fr_ids(self, ms_id: str) -> list[str]:
        """Best-effort fetch of a milestone's FR cluster (``fr_ids``).

        Lets a spec / milestone review cross-reference the milestone's *actual*
        cluster when the caller passes ``ms_id`` but no explicit
        ``related_fr_ids``. Developer unreachable / unknown milestone / bad
        shape all return ``[]`` (cross-reference is best-effort).
        """
        try:
            resp = await self.request(
                agent_type="developer",
                operation="get_milestone",
                args={"milestone_id": ms_id},
            )
        except Exception as exc:  # developer unreachable / transport error
            logger.warning(
                "milestone cluster fetch skipped (developer unreachable): %s", exc
            )
            return []
        payload = _unwrap(resp)
        milestone = payload.get("milestone") if isinstance(payload, dict) else None
        if not isinstance(milestone, dict):
            return []
        fr_ids = milestone.get("fr_ids")
        if not isinstance(fr_ids, list):
            return []
        # Order-preserving dedup — a milestone cluster with duplicate ids must
        # not cause redundant developer fetches / duplicate findings.
        return list(
            dict.fromkeys(
                x.strip() for x in fr_ids if isinstance(x, str) and x.strip()
            )
        )

    @handler("review_artifact")
    async def handle_review_artifact(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._review_artifact(args)

    async def _review_artifact(
        self, args: dict[str, Any], *, evidence: PRReviewEvidence | None = None,
        unit: str = "",
    ) -> dict[str, Any]:
        """Review a planning artifact (FR / spec / milestone) as a full document.

        Sibling to ``review_diff``/``review_pr`` for the artifact-review
        pipeline (fr_reviewer_19c871ab). Validates the artifact ``kind`` +
        ``project``, resolves the body from exactly one ingestion source
        (raw ``content``, a repo ``path`` at ``base_sha``, or a bus
        ``artifact_id``), threads provenance ids into the request metadata,
        forwards to ``review_text`` (full-document framing + per-kind rubric +
        spec/milestone→claude / fr→qwen routing), then **best-effort persists**
        the result as a store artifact and returns its id as
        ``review_artifact_id``. Pass ``persist=false`` to skip persistence.
        A truncated store artifact returns incomplete coverage without running
        a review or persisting a result.
        """
        try:
            kind = _resolve_artifact_kind(args.get("kind"))
        except ArtifactKindError as exc:
            return {"error": str(exc)}

        project = str(args.get("project") or "").strip()
        if not project:
            return {"error": "project is required for review_artifact"}

        # Exactly one ingestion source across content / path / artifact_id.
        sources = [
            name
            for name, val in (
                ("content", args.get("content")),
                ("path", args.get("path")),
                ("artifact_id", args.get("artifact_id")),
            )
            if isinstance(val, str) and val.strip()
        ]
        if not sources:
            return {
                "error": "review_artifact requires exactly one ingestion source: "
                "content, path, or artifact_id"
            }
        if len(sources) > 1:
            return {
                "error": "provide exactly one ingestion source "
                f"(content/path/artifact_id); got {sources}"
            }
        if sources[0] == "artifact_id":
            content, ingest_error = await self._fetch_artifact_body(
                str(args["artifact_id"]).strip()
            )
        else:
            content, ingest_error = _resolve_artifact_content(args)
        if ingest_error is not None:
            return ingest_error

        # Provenance threaded into metadata so findings (and the persisted
        # review record) can reconstruct which artifact was reviewed.
        provenance: dict[str, str] = {}
        for key in ("fr_id", "spec_id", "ms_id"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                provenance[key] = val.strip()
        metadata: dict[str, Any] = {}
        caller_meta = args.get("metadata")
        if isinstance(caller_meta, dict):
            metadata.update(caller_meta)
        metadata["project"] = project
        metadata.update(provenance)

        # Forward to the review_text core. Strip the artifact-only args so they
        # don't leak into review_text (which would ignore them anyway).
        _artifact_only = {
            "kind", "content", "path", "repo_root", "base_sha", "project",
            "fr_id", "spec_id", "ms_id", "metadata", "artifact_id", "persist",
            "related_fr_ids",
        }
        forwarded = {k: v for k, v in args.items() if k not in _artifact_only}
        forwarded["kind"] = kind
        forwarded["content"] = content
        forwarded["metadata"] = metadata
        result = (
            await self.handle_review_text(forwarded) if evidence is None
            else await self._review_text(forwarded, evidence=evidence, unit=unit)
        )

        # Deterministic cross-reference findings for any FR ids the artifact
        # references (e.g. a milestone's cluster). Appended post-distill so the
        # structural concerns always surface; runs only on a clean review.
        raw_ids = args.get("related_fr_ids")
        related_fr_ids = (
            # Order-preserving dedup so duplicate ids don't cause redundant
            # developer fetches or duplicate cross-reference findings.
            list(
                dict.fromkeys(
                    x.strip() for x in raw_ids if isinstance(x, str) and x.strip()
                )
            )
            if isinstance(raw_ids, list)
            else []
        )
        if isinstance(result, dict) and not result.get("error"):
            # Fetch the milestone's FR cluster once and reuse it for both the
            # cross-reference pass and the drift check. Only fetch when actually
            # needed: to derive the cross-ref set (no explicit related_fr_ids) or
            # to drift-check a spec. With explicit ids on a non-spec, the cluster
            # is never used, so the fetch is skipped (explicit ids beat ms_id).
            ms_id = provenance.get("ms_id")
            cluster: list[str] = []
            if ms_id and (not related_fr_ids or kind == "spec"):
                cluster = await self._milestone_fr_ids(ms_id)
            # No explicit related_fr_ids but an ms_id was supplied → cross-ref the
            # milestone's actual FR cluster.
            if not related_fr_ids and cluster:
                related_fr_ids = cluster
            if related_fr_ids:
                xref = await self._cross_reference_frs(related_fr_ids)
                if xref:
                    result.setdefault("findings", []).extend(xref)
            # Fuzzy spec↔milestone drift: does the spec body actually mention the
            # milestone's FR cluster? Spec-only, since the spec is the document
            # whose FR list can drift from the milestone it was drafted from.
            if kind == "spec" and cluster:
                drift = _spec_milestone_drift_findings(content, cluster)
                if drift:
                    result.setdefault("findings", []).extend(drift)

        # Best-effort, append-only persistence (review history). A store
        # failure never fails the review — the result is the deliverable.
        # Persist ONLY on a real boolean True (default when unset). A truthy
        # non-bool — e.g. the string "false" from YAML/JSON tooling — must NOT
        # trigger a store write, so this is `is True`, not a truthiness test.
        if args.get("persist", True) is True and (
            isinstance(result, dict) and not result.get("error")
        ):
            result.update(await self._persist_review(
                result, kind=kind, project=project, provenance=provenance
            ))
        return result

    @handler("list_reviews")
    async def handle_list_reviews(self, args: dict[str, Any]) -> dict[str, Any]:
        """Enumerate persisted artifact-review records (fr_reviewer_19c871ab B1).

        Filters by object id (``fr_id`` / ``spec_id`` / ``ms_id``), ``project``,
        and ``since_days`` recency, newest first. Delegates the filter to the
        store's ``artifact_list`` (``metadata`` subset/AND + ``since`` cutoff,
        SQL-filtered, capped by ``limit`` over the matched set — fr_store_8e5cae37);
        the store returns newest-first, and a defensive sort guards display order.
        """
        metadata: dict[str, str] = {}
        for key in ("fr_id", "spec_id", "ms_id", "project"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                metadata[key] = val.strip()
        try:
            limit = int(args.get("limit") or 50)
        except (TypeError, ValueError):
            return {"error": "limit must be an integer"}
        limit = max(1, limit)

        since_epoch: float | None = None
        raw_days = args.get("since_days")
        if raw_days not in (None, "", 0, 0.0):
            try:
                days = float(raw_days)
            except (TypeError, ValueError):
                return {"error": "since_days must be a number"}
            if days > 0:
                since_epoch = time.time() - days * 86400.0

        store_args: dict[str, Any] = {"kind": _REVIEW_ARTIFACT_KIND, "limit": limit}
        if metadata:
            store_args["metadata"] = metadata
        if since_epoch is not None:
            store_args["since"] = since_epoch
        store = self._artifact_store
        if store is not None:
            from khonliang_bus.store_client import StoreError

            try:
                resp = await store.artifact_list(**store_args)
            except StoreError as exc:
                return _store_error("list_reviews", exc)
        else:
            try:
                resp = await self._store_request("artifact_list", store_args)
            except Exception as exc:  # bus unreachable / transport error
                return {
                    "error": f"list_reviews: store unreachable: {exc}",
                    "error_category": "store_unreachable",
                }
            if not isinstance(resp, dict) or "error" in resp:
                detail = resp.get("error") if isinstance(resp, dict) else "bad store response"
                return {"error": f"list_reviews: store error: {detail}"}

        reviews: list[dict[str, Any]] = []
        for item in resp.get("artifacts") or []:
            if not isinstance(item, dict):
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            reviews.append(
                {
                    "review_artifact_id": item.get("id"),
                    "created_at": item.get("created_at"),
                    "title": item.get("title"),
                    "size_bytes": item.get("size_bytes"),
                    "metadata": meta,
                }
            )
        # Store already orders by created_at DESC and caps to limit; keep a
        # defensive newest-first sort so display order survives any store change.
        reviews.sort(
            key=lambda r: _parse_created_at(r.get("created_at")) or 0.0, reverse=True
        )
        return {"reviews": reviews, "count": len(reviews)}

    @handler("get_review")
    async def handle_get_review(self, args: dict[str, Any]) -> dict[str, Any]:
        """Return a single persisted review by ``review_artifact_id``.

        Fetches the stored ReviewResult JSON from the store and parses it back
        to a dict under ``review``; falls back to ``raw`` text if it doesn't
        parse. Read-only sibling to ``list_reviews``.
        """
        review_artifact_id = str(args.get("review_artifact_id") or "").strip()
        if not review_artifact_id:
            return {"error": "review_artifact_id is required"}
        store = self._artifact_store
        if store is not None:
            from khonliang_bus.store_client import StoreError

            try:
                body, artifact = await self._read_store_artifact(store, review_artifact_id)
            except StoreError as exc:
                return {
                    **_store_error(f"get_review {review_artifact_id!r}", exc),
                    "coverage": "incomplete",
                }
            except _ArtifactReadIncomplete as exc:
                return {
                    "error": f"get_review {review_artifact_id!r}: {exc}",
                    "error_category": "artifact_read_incomplete",
                    "coverage": "incomplete",
                }
            resp = {"text": body, "artifact": artifact, "truncated": False}
        else:
            try:
                resp = await self._store_request(
                    "artifact_get",
                    {
                        "id": review_artifact_id,
                        "offset": 0,
                        "max_chars": _ARTIFACT_GET_MAX_CHARS,
                    },
                )
            except Exception as exc:  # bus unreachable / transport error
                return {
                    "error": f"get_review: store unreachable: {exc}",
                    "error_category": "store_unreachable",
                }
            if not isinstance(resp, dict) or "error" in resp:
                detail = resp.get("error") if isinstance(resp, dict) else "bad store response"
                return {"error": f"get_review {review_artifact_id!r}: {detail}"}
        text = resp.get("text")
        review: Any = None
        if isinstance(text, str) and text.strip():
            try:
                review = json.loads(text)
            except json.JSONDecodeError:
                review = None
        return {
            "review_artifact_id": review_artifact_id,
            "review": review,
            "raw": None if review is not None else text,
            "artifact": resp.get("artifact") if isinstance(resp.get("artifact"), dict) else {},
            "truncated": bool(resp.get("truncated")),
        }

    @handler("sign_off_trailer")
    async def handle_sign_off_trailer(
        self, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Format an ``Agent-Reviewed-by`` trailer line.

        Two shapes:

        - **Result-only**: ``args["result"]`` is a ReviewResult dict
          (typically the output of a previous ``review_text`` /
          ``review_diff`` / ``review_pr`` call). The handler skips
          the review and formats the trailer directly. This is the
          common case — pre-push subagents that already ran the
          review and just need the canonical trailer string.

        - **Pass-through**: when ``result`` is absent or empty,
          forward the remaining args to ``review_text`` (with the
          same ``content`` / ``diff`` alias the consistency FR
          accepts) and format the trailer from the resulting
          ReviewResult. Saves the caller a round-trip.

        Returns ``{"verdict": str, "trailer_line": str}``. Errors
        from either path surface as the standard ``{"error": ...}``
        envelope.
        """
        from reviewer.skills.sign_off_trailer import build_trailer

        role = str(args.get("role") or "khonliang-reviewer")
        reason = str(args.get("reason") or "")

        # Result-only path: caller already ran the review.
        result_dict = args.get("result")
        if isinstance(result_dict, dict) and result_dict:
            try:
                result = ReviewResult.from_dict(result_dict)
            except (TypeError, ValueError, KeyError) as exc:
                return {"error": f"sign_off_trailer: malformed result: {exc}"}
            try:
                return build_trailer(result, role=role, reason=reason)
            except (ValueError, TypeError, AttributeError) as exc:
                # ValueError: documented contract (e.g. errored
                # disposition; build_trailer raises so the caller
                # doesn't ship a sign-off for a review that didn't
                # run).
                # TypeError / AttributeError: defense in depth —
                # build_trailer + the helpers coerce inputs, but a
                # weird-shape payload at the bus boundary could
                # still trip something. Surface the standard error
                # envelope rather than letting the handler crash.
                return {"error": f"sign_off_trailer: {exc}"}

        # Pass-through path: run review_text first, then format.
        # Strip the trailer-only fields so the review-call arg
        # envelope only carries what handle_review_text expects.
        review_args = {
            k: v for k, v in args.items() if k not in {"result", "role", "reason"}
        }
        # Default ``kind`` to ``pr_diff`` when the caller didn't
        # supply one. The canonical pre-push sign-off use case is
        # trailer formatting against a diff, so this default keeps
        # the common shape minimal — a freeform-text caller who
        # wants ``kind="spec"`` (etc.) still passes it explicitly.
        if not review_args.get("kind"):
            review_args["kind"] = "pr_diff"
        review_outcome = await self.handle_review_text(review_args)
        # ReviewResult.to_dict() always includes an ``error`` field
        # (default empty); a truthy check distinguishes the actual
        # error envelope (``{"error": "..."}``) from a normal review
        # result that happens to carry the field empty. If the
        # review surfaces a real error, the outcome lacks the rest
        # of the ReviewResult shape — forward verbatim so the caller
        # sees the same envelope review_text would have returned.
        if review_outcome.get("error") and "request_id" not in review_outcome:
            return review_outcome
        try:
            result = ReviewResult.from_dict(review_outcome)
        except (TypeError, ValueError, KeyError) as exc:
            return {"error": f"sign_off_trailer: malformed review result: {exc}"}
        try:
            return build_trailer(result, role=role, reason=reason)
        except (ValueError, TypeError, AttributeError) as exc:
            # ValueError: documented contract (errored disposition).
            # TypeError / AttributeError: defense in depth against
            # a weird-shape payload at the bus boundary.
            # Don't ship a trailer for a failed review — surface
            # the error envelope so the caller sees the failure
            # rather than a misleading ``approved`` sign-off built
            # from zero findings.
            return {"error": f"sign_off_trailer: {exc}"}

    @handler("usage_summary")
    async def handle_usage_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        """Return token + cost aggregates grouped by (backend, model).

        Storage failures (DB path unreadable, permission issue, bad
        YAML on seed) surface as a structured ``{"error": "..."}``
        response rather than raising — keeps the skill surface from
        crashing out when the store is broken.
        """
        try:
            store = self._ensure_usage_store()
            summaries = store.summarize(
                backend=(args.get("backend") or None),
                model=(args.get("model") or None),
                since=_positive_float_or_none(args.get("since")),
                until=_positive_float_or_none(args.get("until")),
            )
        except Exception as exc:
            logger.warning("usage_summary failed: %s", exc)
            return {
                "error": f"usage_summary failed: {exc}",
                "entries": [],
                "total_rows": 0,
                "total_cost_usd": 0.0,
            }
        return {
            "entries": [s.to_dict() for s in summaries],
            "total_rows": sum(s.rows for s in summaries),
            "total_cost_usd": sum(s.total_cost_usd for s in summaries),
        }

    @handler("list_models")
    async def handle_list_models(self, args: dict[str, Any]) -> dict[str, Any]:
        """Enumerate registered backends + declared models.

        Optional ``backend`` filter narrows the response to a single
        backend (or empty when unknown). The cheap availability probe
        in :class:`ProviderRegistry` reports whether the binary / auth
        is in place but does NOT exercise the model — that's what
        :meth:`ReviewProvider.healthcheck` is for.
        """
        backend_filter = args.get("backend")
        if isinstance(backend_filter, str) and backend_filter:
            filt: str | None = backend_filter
        else:
            filt = None
        try:
            registrations = self._ensure_registry().list(backend=filt)
        except Exception as exc:
            logger.warning("list_models failed: %s", exc)
            return {
                "error": f"list_models failed: {exc}",
                "providers": [],
            }
        return {
            "providers": [r.to_dict() for r in registrations],
        }

    # -- internals -----------------------------------------------------

    async def _record_usage(self, result: ReviewResult) -> None:
        """Persist the usage event + emit ``reviewer.usage`` on the bus.

        Called from the review handlers after provider.review() returns.
        Zero-cost events (Ollama-backed) get their ``estimated_api_cost_usd``
        back-filled from the ``model_pricing`` table before storage.

        Every failure path — store open/create, cost back-fill, write,
        publish — is wrapped so accounting problems never propagate
        into the caller's review. That's the whole point of this
        method being separate from the review flow itself.
        """
        if result.usage is None:
            return
        try:
            store = self._ensure_usage_store()
        except Exception as exc:
            logger.warning("reviewer usage store unavailable: %s", exc)
            return

        try:
            filled = store.back_fill_cost(result.usage)
        except Exception as exc:
            logger.warning("reviewer usage back_fill_cost failed: %s", exc)
            filled = result.usage
        # Mutate the result so the caller sees the back-filled cost too.
        result.usage = filled

        try:
            store.write_usage(filled)
        except Exception as exc:
            logger.warning("reviewer_usage write failed: %s", exc)

        try:
            await self.publish("reviewer.usage", filled.to_dict())
        except RuntimeError as exc:
            # Agent not connected (tests, dry-run) — expected in those paths.
            logger.debug("skipping reviewer.usage publish: %s", exc)
        except Exception as exc:
            logger.warning("reviewer.usage publish failed: %s", exc)

    def _ensure_selector(self) -> ProviderSelector:
        if self._injected_selector is not None:
            return self._injected_selector
        if self._cached_selector is None:
            self._cached_selector = self._build_default_selector()
        return self._cached_selector

    def _ensure_github_client(self) -> ReviewerGithubClient:
        if self._injected_github is not None:
            return self._injected_github
        if self._cached_github is None:
            self._cached_github = ReviewerGithubClient()
        return self._cached_github

    def _operator_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return Path(self.config_path).parent / path if not path.is_absolute() else path

    @cached_property
    def _github_app(self) -> ReviewerGithubClient | None:
        if self._injected_github_app is not None:
            return self._injected_github_app
        cfg = self._load_config().get("github_app")
        if cfg is None:
            return None
        try:
            app_id = cfg["app_id"]
            installation_id = cfg["installation_id"]
            if any(type(value) is not int or value <= 0 for value in (app_id, installation_id)):
                raise ValueError("GitHub App IDs must be positive integers")
            return ReviewerGithubClient.for_app(
                app_id=app_id, installation_id=installation_id,
                private_key=self._operator_path(cfg["private_key_path"]).read_text(),
            )
        except (ImportError, OSError, KeyError, TypeError, ValueError):
            raise ValueError("invalid github_app configuration or unreadable PEM") from None

    def _independence_policy(self) -> IndependencePolicy | None:
        import yaml

        path = _as_dict(self._load_config().get("review_integrity")).get("policy_path")
        if not path:
            return None
        try:
            with self._operator_path(path).open() as stream:
                policy = load_policy(yaml.safe_load(stream))
            if policy.mode != "different_vendor":
                raise ValueError("review integrity requires different_vendor")
            return policy
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            logger.warning("reviewer.pr: independence policy unavailable: %s", exc)
            return None

    async def _independent_local_candidate(
        self, selector: ProviderSelector, backend: str, model: str,
        evidence: PRReviewEvidence,
    ) -> tuple[ReviewProvider, str] | None:
        # Preserve the operator's local preference and rule-table model,
        # then consider the two built-in local backends' configured defaults.
        configured = self._load_config().get("default_provider")
        if backend == "tabbyapi" and configured == "ollama":
            backend, model = configured, None
        checked: dict[str, None] = {}
        for name, pin in dict.fromkeys(((backend, model), ("tabbyapi", None), ("ollama", None))):
            if name not in ("tabbyapi", "ollama") or name not in selector.providers:
                continue
            provider, chosen = selector.select(backend=name, model=pin)
            candidate = candidate_model(provider, chosen)
            if candidate in checked or candidate.endswith(":cloud"):
                continue
            checked[candidate] = None
            if not evidence.independent(candidate):
                continue
            available = getattr(provider, "is_available", None)
            if available is None or await available():
                return provider, chosen
        for candidate in checked:
            evidence.independent(candidate, report=True)
        if not checked and evidence.policy is not None:
            evidence.independent("", report=True)
        evidence.add("no_eligible_reviewer")
        return None

    def _ensure_usage_store(self) -> UsageStore:
        if self._injected_store is not None:
            return self._injected_store
        if self._cached_store is None:
            config = self._load_config()
            db_path = str(config.get("db_path") or "data/reviewer.db")
            store = open_usage_store(db_path)
            try:
                seeded = store.seed_pricing_if_empty(load_default_pricing())
                if seeded:
                    logger.info("seeded %d default pricing rows", seeded)
            except Exception as exc:
                # Seeding is best-effort — missing YAML or parse error
                # shouldn't block agent startup.
                logger.warning("default pricing seed failed: %s", exc)
            self._cached_store = store
        return self._cached_store

    def _ensure_registry(self) -> ProviderRegistry:
        if self._injected_registry is not None:
            return self._injected_registry
        if self._injected_selector is not None:
            # Test harnesses inject only a selector when they don't
            # care about list_models metadata. Derive a minimal
            # registry from the selector's provider map so
            # ``list_models`` enumerates the SAME backends the
            # selector resolves to. Without this, the agent would
            # silently call ``_build_default_registry`` and
            # instantiate real providers (claude/codex/ollama) under
            # the hood — defeating the harness's isolation contract.
            # The derived registry has no declared_models / default
            # metadata; ``list_models`` callers see backends + a
            # default-empty list, which is the truthful answer for
            # an injection that didn't supply that information.
            if self._cached_registry is None:
                derived = ProviderRegistry()
                for provider in self._injected_selector.providers.values():
                    derived.register(provider)
                self._cached_registry = derived
            return self._cached_registry
        if self._cached_registry is None:
            self._cached_registry = self._build_default_registry()
        return self._cached_registry

    def _external_providers_setup(
        self,
    ) -> tuple[ProviderRegistry, dict[str, Any], dict[str, list[str]]]:
        """Shared setup for both registry-construction paths: a fresh
        registry with claude_cli/codex_cli/gh_copilot already
        registered (identical for both, since only ollama/tabbyapi
        diverge between the live gatewayed path and the offline
        direct-engine path -- fr_reviewer_50a5b842 codex review
        finding), plus the raw ``providers.<backend>`` config dict and
        the declared-models-by-backend map both callers still need for
        their own ollama/tabbyapi registration.
        """
        config = self._load_config()
        providers_cfg = _as_dict(config.get("providers"))
        claude_cfg = _as_dict(providers_cfg.get("claude_cli"))
        codex_cfg = _as_dict(providers_cfg.get("codex_cli"))
        copilot_cfg = _as_dict(providers_cfg.get("gh_copilot"))

        # Per-backend declared-models comes from the pricing YAML;
        # operators add a row per (backend, model) they care about,
        # and list_models surfaces them. Falling through to an empty
        # list is fine — the registry will just show the per-provider
        # default in that case.
        try:
            pricing_rows = load_default_pricing()
        except Exception as exc:
            logger.warning("default pricing seed failed: %s", exc)
            pricing_rows = []
        declared_by_backend: dict[str, list[str]] = {}
        for row in pricing_rows:
            declared_by_backend.setdefault(row.backend, []).append(row.model)

        registry = ProviderRegistry()
        claude_default = str(claude_cfg.get("default_model") or "")
        registry.register(
            ClaudeCliProvider(
                ClaudeCliProviderConfig(
                    binary=str(claude_cfg.get("binary") or "claude"),
                    default_model=claude_default,
                )
            ),
            default_model=claude_default,
            declared_models=declared_by_backend.get("claude_cli", []),
        )
        registry.register(
            CodexCliProvider(
                CodexCliProviderConfig(
                    binary=str(codex_cfg.get("binary") or "codex"),
                    default_model=str(codex_cfg.get("default_model") or ""),
                )
            ),
            default_model=str(codex_cfg.get("default_model") or ""),
            declared_models=declared_by_backend.get("codex_cli", []),
        )
        copilot_default = str(copilot_cfg.get("default_model") or "")
        copilot_effort = str(copilot_cfg.get("reasoning_effort") or "")
        registry.register(
            GhCopilotProvider(
                GhCopilotProviderConfig(
                    binary=str(copilot_cfg.get("binary") or "copilot"),
                    default_model=copilot_default,
                    reasoning_effort=copilot_effort,
                )
            ),
            default_model=copilot_default,
            declared_models=declared_by_backend.get("gh_copilot", []),
        )
        return registry, providers_cfg, declared_by_backend

    def _build_direct_engine_registry(self) -> ProviderRegistry:
        """Registry variant with ollama/tabbyapi wired to their DIRECT
        HTTP providers (bypassing the dispatcher gateway entirely).

        For the offline comparison tools (``reviewer/tools/benchmark_sweep.py``,
        ``reviewer/tools/fp_regression.py``) ONLY — fr_reviewer_50a5b842
        codex review finding: those tools exist to measure controlled
        A/B engine behavior, and routing them through
        ``_build_default_registry``'s dispatcher-gatewayed providers
        would silently change what they benchmark. The live bus-skill
        path (``_ensure_registry``/``_build_default_registry``) must
        NOT call this — it's the one path this FR explicitly reroutes.
        """
        registry, providers_cfg, declared_by_backend = self._external_providers_setup()
        ollama_cfg = _as_dict(providers_cfg.get("ollama"))
        tabbyapi_cfg = _as_dict(providers_cfg.get("tabbyapi"))

        ollama_default = str(
            ollama_cfg.get("default_model") or "deepseek-coder-v2:16b"
        )
        ollama_format_raw = ollama_cfg.get("format")
        ollama_format = (
            ollama_format_raw
            if isinstance(ollama_format_raw, str) and ollama_format_raw
            else None
        )
        ollama_num_ctx_raw = ollama_cfg.get("num_ctx")
        ollama_num_ctx = (
            ollama_num_ctx_raw
            if isinstance(ollama_num_ctx_raw, int)
            and not isinstance(ollama_num_ctx_raw, bool)
            and ollama_num_ctx_raw > 0
            else None
        )
        ollama_api_key_raw = ollama_cfg.get("api_key")
        ollama_api_key = (
            ollama_api_key_raw.strip()
            if isinstance(ollama_api_key_raw, str) and ollama_api_key_raw.strip()
            else None
        )
        ollama_retry_raw = ollama_cfg.get("retry_on_timeout")
        ollama_retry_on_timeout = (
            ollama_retry_raw if isinstance(ollama_retry_raw, bool) else None
        )
        registry.register(
            OllamaProvider(
                OllamaProviderConfig(
                    base_url=str(
                        ollama_cfg.get("base_url")
                        or "http://localhost:11434/v1"
                    ),
                    default_model=ollama_default,
                    num_ctx=ollama_num_ctx,
                    format=ollama_format,
                    **(
                        {"retry_on_timeout": ollama_retry_on_timeout}
                        if ollama_retry_on_timeout is not None
                        else {}
                    ),
                    **({"api_key": ollama_api_key} if ollama_api_key else {}),
                )
            ),
            default_model=ollama_default,
            declared_models=declared_by_backend.get("ollama", []),
        )
        tabby_default = str(
            tabbyapi_cfg.get("default_model") or DEFAULT_REVIEWER_MODEL
        )
        tabby_api_key_raw = tabbyapi_cfg.get("api_key")
        tabby_api_key = (
            tabby_api_key_raw.strip()
            if isinstance(tabby_api_key_raw, str) and tabby_api_key_raw.strip()
            else None
        )
        from reviewer.credentials import get_tabbyapi_key
        tabby_timeout_raw = tabbyapi_cfg.get("timeout_seconds")
        tabby_timeout = (
            float(tabby_timeout_raw)
            if isinstance(tabby_timeout_raw, (int, float))
            and not isinstance(tabby_timeout_raw, bool)
            and tabby_timeout_raw > 0
            else None
        )
        registry.register(
            TabbyAPIProvider(
                TabbyAPIProviderConfig(
                    base_url=str(
                        tabbyapi_cfg.get("base_url")
                        or "http://localhost:5000/v1"
                    ),
                    default_model=tabby_default,
                    **({"api_key": tabby_api_key} if tabby_api_key else {}),
                    **(
                        {"timeout_seconds": tabby_timeout}
                        if tabby_timeout is not None
                        else {}
                    ),
                ),
                api_key_provider=get_tabbyapi_key,
            ),
            default_model=tabby_default,
            declared_models=declared_by_backend.get("tabbyapi", []),
        )
        return registry

    def _build_default_registry(self) -> ProviderRegistry:
        """Construct the canonical, LIVE ProviderRegistry from agent
        config -- the one ``_ensure_registry``/bus skills use.

        Registers ClaudeCli / CodexCli / GhCopilot under their
        canonical backend names (shared with
        :meth:`_build_direct_engine_registry` via
        :meth:`_external_providers_setup`), then ollama/tabbyapi as
        dispatcher-gatewayed ``DispatcherProvider`` instances.
        Registration order is insertion order; ``list_models`` returns
        providers in that order.
        """
        registry, providers_cfg, declared_by_backend = self._external_providers_setup()
        ollama_cfg = _as_dict(providers_cfg.get("ollama"))
        tabbyapi_cfg = _as_dict(providers_cfg.get("tabbyapi"))
        dispatcher_cfg = _as_dict(providers_cfg.get("dispatcher"))

        # fr_reviewer_50a5b842: "internal" LLM access (tabbyapi + ollama
        # -- the self-hosted stack that competes for the shared local
        # GPU / runs through our own ollama daemon) is gatewayed through
        # khonliang-dispatcher instead of each provider opening its own
        # HTTP connection. claude_cli/codex_cli/gh_copilot are external,
        # no local GPU/VRAM footprint, and stay untouched (confirmed
        # with the maintainer -- external-LLM gatewaying is a reasonable
        # future FR, not required now).
        #
        # ``default_model`` is threaded onto EACH instance's OWN
        # ``DispatcherProviderConfig.default_model`` now (codex review
        # finding, round 2) -- not just registry/list_models metadata.
        # Every call reaching a DispatcherProvider without an explicit
        # ``request.metadata["model"]`` override falls back to this
        # per-instance pin, restoring exact backend-pin semantics from
        # the old OllamaProviderConfig/TabbyAPIProviderConfig
        # (``_resolve_model``): a caller/rule-table/degrade-path choice
        # of "this specific backend" must stay pinned to it, not be
        # handed to the dispatcher's skill resolver to redecide across
        # both internal engines. See DispatcherProviderConfig.default_model's
        # own docstring for the full reasoning.
        #
        # codex review finding (round 4): using `or` here made it
        # impossible to configure an intentionally EMPTY
        # providers.<backend>.default_model -- the one way an operator
        # opts a gatewayed backend fully into the dispatcher's
        # skill_policy.yaml routing (see DispatcherProviderConfig.default_model).
        # An `or` fallback treats explicit "" the same as the key being
        # absent entirely, silently forcing the hardcoded fallback
        # model and making skill=request.kind unreachable from config.
        # Distinguish "key absent" (`None` -- apply the backward-compat
        # fallback) from "key present, possibly empty" (respect it
        # verbatim, including "").
        ollama_default_raw = ollama_cfg.get("default_model")
        ollama_default = (
            str(ollama_default_raw)
            if ollama_default_raw is not None
            else "deepseek-coder-v2:16b"
        )
        tabby_default_raw = tabbyapi_cfg.get("default_model")
        tabby_default = (
            str(tabby_default_raw)
            if tabby_default_raw is not None
            else DEFAULT_REVIEWER_MODEL
        )
        # codex review finding (round 3): forwarded generation options
        # were dropped entirely on the gatewayed path. num_ctx is the
        # one Ollama tuning knob DispatcherProvider can still honor
        # (see DispatcherProviderConfig.num_ctx / _build_engine_options
        # in dispatcher_provider.py for why ``format`` can't be).
        ollama_num_ctx_raw = ollama_cfg.get("num_ctx")
        ollama_num_ctx = (
            ollama_num_ctx_raw
            if isinstance(ollama_num_ctx_raw, int)
            and not isinstance(ollama_num_ctx_raw, bool)
            and ollama_num_ctx_raw > 0
            else None
        )
        dispatcher_base_url = str(
            dispatcher_cfg.get("base_url") or "http://localhost:8790"
        )
        dispatcher_deadline_raw = dispatcher_cfg.get("deadline_s")
        dispatcher_deadline = (
            float(dispatcher_deadline_raw)
            if isinstance(dispatcher_deadline_raw, (int, float))
            and not isinstance(dispatcher_deadline_raw, bool)
            and dispatcher_deadline_raw > 0
            else None
        )
        dispatcher_deadline_kwargs = (
            {"deadline_s": dispatcher_deadline}
            if dispatcher_deadline is not None
            else {}
        )
        # codex review finding (round 5): DispatcherClient defaults its
        # own httpx transport timeout to 30s, unrelated to deadline_s
        # (the wall-clock budget dispatcher_lib's own retry loop holds
        # across attempts) -- a single POST /v1/submit call can
        # legitimately take up to deadline_s while the dispatcher
        # queues/admits/swaps a model, so a 30s transport timeout would
        # fire mid-request on anything longer, get treated as a
        # retryable transport error, and spin through retries instead
        # of ever completing. Must be at least as generous as the
        # configured (or default) deadline_s.
        effective_deadline_s = (
            dispatcher_deadline
            if dispatcher_deadline is not None
            else DispatcherProviderConfig().deadline_s
        )
        dispatcher_client = DispatcherClient(
            base_url=dispatcher_base_url,
            caller="khonliang-reviewer",
            timeout=effective_deadline_s,
        )
        registry.register(
            DispatcherProvider(
                "ollama",
                DispatcherProviderConfig(
                    base_url=dispatcher_base_url,
                    default_model=ollama_default,
                    num_ctx=ollama_num_ctx,
                    **dispatcher_deadline_kwargs,
                ),
                client=dispatcher_client,
            ),
            default_model=ollama_default,
            declared_models=declared_by_backend.get("ollama", []),
        )
        registry.register(
            DispatcherProvider(
                "tabbyapi",
                DispatcherProviderConfig(
                    base_url=dispatcher_base_url,
                    default_model=tabby_default,
                    **dispatcher_deadline_kwargs,
                ),
                client=dispatcher_client,
            ),
            default_model=tabby_default,
            declared_models=declared_by_backend.get("tabbyapi", []),
        )
        return registry

    def _build_direct_engine_selector(self) -> ProviderSelector:
        """Selector variant over :meth:`_build_direct_engine_registry`
        -- for the offline comparison tools (fr_reviewer_50a5b842
        codex review finding), mirroring :meth:`_build_default_selector`
        exactly except for which registry backs it. Not cached (unlike
        ``_ensure_selector``): these tools construct one short-lived
        ``ReviewerAgent`` per invocation, so there's no repeated-call
        cost to amortize."""
        config = self._load_config()
        resolved_backend = str(
            config.get("default_provider") or DEFAULT_REVIEWER_BACKEND
        )
        configured_model = str(config.get("default_model") or "")
        return ProviderSelector(
            self._build_direct_engine_registry().providers,
            SelectorConfig(
                default_backend=resolved_backend,
                default_model=configured_model,
                default_models=_coerce_default_models(config.get("default_models")),
            ),
        )

    def _build_default_selector(self) -> ProviderSelector:
        config = self._load_config()
        resolved_backend = str(
            config.get("default_provider") or DEFAULT_REVIEWER_BACKEND
        )
        # ``default_model`` stays whatever the operator pinned, else the
        # empty "let the provider decide" sentinel — for EVERY backend
        # (codex round-4 P1 + round-5 P2). The provider default is the
        # single source of truth for an unpinned model id, and it is
        # itself config-driven (``providers.<backend>.default_model`` →
        # packaged constant), so nothing here needs to re-pair models
        # with backends.
        configured_model = str(config.get("default_model") or "")
        return ProviderSelector(
            self._ensure_registry().providers,
            SelectorConfig(
                default_backend=resolved_backend,
                default_model=configured_model,
                default_models=_coerce_default_models(config.get("default_models")),
            ),
        )

    def _load_config(self) -> dict[str, Any]:
        """Load ``self.config_path`` as YAML, tolerating missing file / pyyaml / parse or IO errors.

        Every failure path falls back to an empty dict so the agent can
        still start with defaults — useful for tests, first-run setups,
        and operator misconfiguration that would otherwise crash the
        first skill call.
        """
        path = getattr(self, "config_path", "") or ""
        if not path:
            return {}
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("pyyaml not installed; using default reviewer config")
            return {}
        try:
            with open(path) as f:
                loaded = yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning("reviewer config %s not found; using defaults", path)
            return {}
        except yaml.YAMLError as exc:
            logger.warning(
                "reviewer config %s failed to parse (%s); using defaults", path, exc
            )
            return {}
        except OSError as exc:
            # Covers PermissionError, IsADirectoryError, and other IO failures.
            logger.warning(
                "reviewer config %s not readable (%s); using defaults", path, exc
            )
            return {}
        if isinstance(loaded, dict):
            return loaded
        if loaded is not None:
            logger.warning(
                "reviewer config %s must have a mapping at the YAML root; "
                "got %s; using defaults",
                path,
                type(loaded).__name__,
            )
        return {}


def create_reviewer_agent(
    *, agent_id: str, bus_url: str, config_path: str
) -> ReviewerAgent:
    agent = ReviewerAgent(
        agent_id=agent_id,
        bus_url=bus_url,
        config_path=config_path,
    )
    return agent


def main() -> None:
    from khonliang_bus import add_version_flag

    parser = argparse.ArgumentParser(
        prog="khonliang-reviewer",
        description="khonliang-reviewer bus agent",
    )
    add_version_flag(parser)
    parser.add_argument(
        "command",
        nargs="?",
        choices=["install", "uninstall", "backfill-review-holds"],
        help="install, uninstall, or register Store holds from an operator manifest",
    )
    parser.add_argument("--id", default="reviewer-primary")
    parser.add_argument("--bus", default="http://localhost:8787")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--artifact-ids-file", type=Path,
        help="manifest with one review/disagreement artifact ID per line (backfill-review-holds only)",
    )
    args = parser.parse_args()
    if (args.command == "backfill-review-holds") != (args.artifact_ids_file is not None):
        parser.error("backfill-review-holds requires --artifact-ids-file, only valid for that command")
    if args.artifact_ids_file is not None:
        try:
            artifact_ids = args.artifact_ids_file.read_text(encoding="utf-8").split()
        except (OSError, UnicodeError) as exc:
            parser.error(f"cannot read artifact IDs: {exc}")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    if args.command in ("install", "uninstall"):
        ReviewerAgent.from_cli(
            [
                args.command,
                "--id", args.id,
                "--bus", args.bus,
                "--config", args.config,
            ]
        )
        return

    agent = create_reviewer_agent(
        agent_id=args.id,
        bus_url=args.bus,
        config_path=args.config,
    )
    if args.command == "backfill-review-holds":
        from khonliang_bus.store_client import StoreClient

        async def backfill() -> dict[str, Any]:
            async with agent._http:
                return await agent._backfill_artifact_holds(StoreClient(agent), artifact_ids)

        report = asyncio.run(backfill())
        print(json.dumps(report))
        if report["failures"]:
            raise SystemExit(1)
        return
    asyncio.run(agent.start())


if __name__ == "__main__":
    main()
