"""Trusted in-process evidence for a PR receipt; never sourced from skill args."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any

from khonliang_reviewer import SEVERITY_ORDER, ReviewResult
from khonliang_reviewer.review_integrity import (
    AuthorTrailer,
    IndependencePolicy,
    ReviewCoverage,
    ReviewerModel,
    ReviewReceiptV1,
    evaluate,
    extract_author_trailers,
    lineage_digest,
)


UNKNOWN_AUTHOR = AuthorTrailer("unknown", "reviewer/1")
_MODEL_NAMESPACES = {
    "claude_cli": "anthropic",
    "codex_cli": "openai",
    "gh_copilot": "github-copilot",
}


def model_selector(backend: str, model: object) -> str:
    if not isinstance(model, str) or not model.strip():
        return ""
    # The backend defines the selector namespace. Slashes in the model's own
    # ID (e.g. a Hub namespace) do not identify the serving provider.
    return f"{_MODEL_NAMESPACES.get(backend, backend)}/{model.strip()}"


def candidate_model(provider: Any, selected: str) -> str:
    return model_selector(
        provider.name,
        selected or getattr(getattr(provider, "config", None), "default_model", ""),
    )


def authorship(messages: dict[str, str]) -> tuple[str, tuple[AuthorTrailer, ...]]:
    manifest = {}
    for commit, message in messages.items():
        try:
            entries = extract_author_trailers(message)
        except ValueError:
            entries = ()
        manifest[commit] = entries or (UNKNOWN_AUTHOR,)
    # Preserve the original trailers in the digest. A human trailer isn't
    # self-authenticating, and this consumer has no maintainer attestations.
    authors = tuple(
        UNKNOWN_AUTHOR if entry.kind == "human" else entry
        for entries in manifest.values() for entry in entries
    )
    return lineage_digest(manifest), authors


@dataclass
class ObservedReviewResult(ReviewResult):
    """Successful parser result with optional evidence from engine metadata."""

    serving_model: str = ""
    coverage_reason: str = "coverage_unverified"

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.pop("serving_model")
        data.pop("coverage_reason")
        return data

    def observe_ollama(
        self, response: dict[str, Any], prompt: str, num_ctx: int, text: str | None,
    ) -> None:
        """Attest only a complete native response with ample prompt headroom."""
        self.serving_model = model_selector("ollama", response.get("model"))
        if response.get("done_reason") == "length":
            self.coverage_reason = "truncated"
            return
        if response.get("done") is not True or response.get("done_reason") != "stop":
            return
        tokens_in = response.get("prompt_eval_count")
        tokens_out = response.get("eval_count")
        if not (
            type(tokens_in) is int and tokens_in > 0
            and type(tokens_out) is int and tokens_out > 0
        ):
            return
        # Use bytes, not a best-guess token estimate, plus room for the chat
        # template. Also reject results that reached the reported budget.
        if max(len(prompt.encode("utf-8")) + 512, tokens_in) + tokens_out >= num_ctx:
            self.coverage_reason = "truncated"
            return
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return
        findings = payload.get("findings") if isinstance(payload, dict) else None
        if (
            not isinstance(findings, list)
            or not isinstance(payload.get("summary"), str)
            or any(not isinstance(f, dict) or f.get("severity") not in SEVERITY_ORDER
                   or not isinstance(f.get("title"), str) or not f["title"].strip()
                   or not isinstance(f.get("body"), str) for f in findings)
        ):
            self.coverage_reason = "malformed_review"
            return
        self.coverage_reason = ""


@dataclass
class PRReviewEvidence:
    policy: IndependencePolicy | None
    authors: tuple[AuthorTrailer, ...]
    reasons: dict[str, None] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    blocking: bool = False

    def add(self, *reasons: str) -> None:
        self.reasons.update(dict.fromkeys(reasons))

    def independent(self, selector: str, *, report: bool = False) -> bool:
        if self.policy is None:
            return False
        decision = evaluate(self.authors, (selector,), self.policy)
        if report and not decision.independent:
            self.add(*decision.reasons)
        return decision.independent

    def record(self, unit: str, result: ReviewResult) -> None:
        if result.error or result.disposition != "posted":
            self.add("incomplete_review")
            return
        if not isinstance(result, ObservedReviewResult):
            self.add("unknown_reviewer_model", "coverage_unverified")
            return
        if result.coverage_reason:
            self.add(result.coverage_reason)
        if not result.serving_model:
            self.add("unknown_reviewer_model")
        elif not result.coverage_reason:
            self.units[unit] = result.serving_model
        self.blocking |= any(f.severity == "concern" for f in result.findings)

    def receipt(self, *, request_id: str, repo_id: int, pr_number: int,
                head_sha: str, base_sha: str, merge_base_sha: str,
                digest: str, expected: int) -> ReviewReceiptV1 | None:
        if not expected or len(self.units) != expected:
            self.add("incomplete_review")
        if self.policy is None or self.reasons:
            return None
        by_model: dict[str, list[str]] = {}
        for unit, selector in self.units.items():
            by_model.setdefault(selector, []).append(unit)
        decision = evaluate(self.authors, by_model, self.policy)
        if not decision.independent:
            self.add(*decision.reasons)
            return None
        reviewers = []
        try:
            for selector, units in by_model.items():
                lineage = self.policy.resolve(selector)
                assert lineage is not None  # validated by evaluate()
                reviewers.append(ReviewerModel(selector, lineage.vendor, lineage.family, tuple(units)))
            return ReviewReceiptV1(
                version=1, request_id=request_id, repo_id=repo_id, pr_number=pr_number,
                head_sha=head_sha, base_sha=base_sha, merge_base_sha=merge_base_sha,
                author_lineage_digest=digest, policy_id=self.policy.policy_id,
                reviewer_models=tuple(reviewers),
                disposition="changes_requested" if self.blocking else "approved",
                coverage=ReviewCoverage(True, False, expected, len(self.units), ()),
                reviewed_at=datetime.now(timezone.utc).isoformat(),
            )
        except ValueError:
            self.add("invalid_receipt_evidence")
            return None
