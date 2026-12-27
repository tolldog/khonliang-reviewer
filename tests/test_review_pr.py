"""Tests for :meth:`ReviewerAgent.handle_review_pr` + the GitHub formatter."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from khonliang_bus.testing import AgentTestHarness

from khonliang_reviewer import (
    ReviewFinding,
    ReviewProvider,
    ReviewRequest,
    ReviewResult,
    UsageEvent,
)
from reviewer.agent import ReviewerAgent, _format_for_github
from reviewer.github_client import (
    GithubClientError,
    GithubNotFoundError,
    PRMetadata,
    SubmittedReview,
)
from reviewer.selector import ProviderSelector, SelectorConfig


# ---------------------------------------------------------------------------
# _format_for_github (pure)
# ---------------------------------------------------------------------------


def test_format_empty_result_returns_placeholder_body():
    body, comments = _format_for_github({"summary": "", "findings": []})
    assert body == "No findings."
    assert comments == []


def test_format_summary_only_result():
    body, comments = _format_for_github(
        {"summary": "Looks fine.", "findings": []}
    )
    assert body == "Looks fine."
    assert comments == []


def test_format_anchored_finding_produces_inline_comment():
    body, comments = _format_for_github(
        {
            "summary": "LGTM with one nit.",
            "findings": [
                {
                    "severity": "nit",
                    "title": "Variable name",
                    "body": "`paths` mis-names a str return.",
                    "path": "README.md",
                    "line": 66,
                    "suggestion": "tree = trace_chain(...)",
                }
            ],
        }
    )
    assert body == "LGTM with one nit."
    assert len(comments) == 1
    comment = comments[0]
    assert comment["path"] == "README.md"
    assert comment["line"] == 66
    assert comment["side"] == "RIGHT"
    assert "🟢 Nit" in comment["body"]
    assert "Variable name" in comment["body"]
    assert "`paths` mis-names" in comment["body"]
    assert "```suggestion" in comment["body"]
    assert "tree = trace_chain" in comment["body"]


def test_format_summary_level_finding_appended_to_body():
    body, comments = _format_for_github(
        {
            "summary": "Overall review.",
            "findings": [
                {
                    "severity": "comment",
                    "title": "General observation",
                    "body": "Consider consolidating duplicate code.",
                    "path": None,
                    "line": None,
                }
            ],
        }
    )
    assert "Overall review." in body
    assert "Additional notes" in body
    assert "🟡 Comment" in body
    assert "General observation" in body
    assert "duplicate code" in body
    assert comments == []


def test_format_zero_line_finding_falls_back_to_summary_level():
    """GitHub rejects line=0; the formatter must demote to summary-level."""
    body, comments = _format_for_github(
        {
            "summary": "",
            "findings": [
                {
                    "severity": "nit",
                    "title": "Zero line",
                    "body": "bad line number",
                    "path": "a.py",
                    "line": 0,
                }
            ],
        }
    )
    assert comments == []
    assert "Zero line" in body


def test_format_negative_line_finding_falls_back_to_summary_level():
    """Similarly, negative line numbers can't anchor — demote, don't post."""
    body, comments = _format_for_github(
        {
            "summary": "",
            "findings": [
                {
                    "severity": "nit",
                    "title": "Negative line",
                    "body": "x",
                    "path": "a.py",
                    "line": -3,
                }
            ],
        }
    )
    assert comments == []
    assert "Negative line" in body


def test_format_bool_line_finding_falls_back_to_summary_level():
    """`bool` subclasses `int`; `True`/`False` must NOT pass as line numbers."""
    for val in (True, False):
        body, comments = _format_for_github(
            {
                "summary": "",
                "findings": [
                    {
                        "severity": "nit",
                        "title": "Bool line",
                        "body": "x",
                        "path": "a.py",
                        "line": val,
                    }
                ],
            }
        )
        assert comments == []
        assert "Bool line" in body


def test_format_additional_notes_heading_even_with_empty_summary():
    """Summary-level findings must carry the heading even without a top summary."""
    body, comments = _format_for_github(
        {
            "summary": "",
            "findings": [
                {
                    "severity": "nit",
                    "title": "Style",
                    "body": "Prefer trailing commas.",
                    "path": None,
                    "line": None,
                }
            ],
        }
    )
    assert body.startswith("### Additional notes")
    assert "🟢 Nit" in body
    assert comments == []


def test_format_mixed_anchored_and_summary_level_findings():
    body, comments = _format_for_github(
        {
            "summary": "Two findings.",
            "findings": [
                {
                    "severity": "concern",
                    "title": "Missing tests",
                    "body": "Empty-input path uncovered.",
                    "path": "pkg/mod.py",
                    "line": 42,
                },
                {
                    "severity": "nit",
                    "title": "Style",
                    "body": "Prefer trailing commas.",
                    "path": None,
                    "line": None,
                },
            ],
        }
    )
    assert len(comments) == 1
    assert comments[0]["path"] == "pkg/mod.py"
    assert "Additional notes" in body
    assert "🟢 Nit" in body
    assert "🔴 Concern" not in body  # concern is inline, not in body
    assert comments[0]["body"].startswith("**🔴 Concern")


def test_format_skips_non_dict_finding_items():
    body, comments = _format_for_github(
        {
            "summary": "ok",
            "findings": [
                "rogue string",
                None,
                42,
                {
                    "severity": "nit",
                    "title": "valid",
                    "body": "x",
                    "path": "a.py",
                    "line": 1,
                },
            ],
        }
    )
    assert len(comments) == 1
    assert comments[0]["body"].startswith("**🟢 Nit — valid")


def test_format_tolerates_non_list_findings():
    body, comments = _format_for_github({"summary": "s", "findings": "not-a-list"})
    assert body == "s"
    assert comments == []


# ---------------------------------------------------------------------------
# Fakes for review_pr tests
# ---------------------------------------------------------------------------


class _RecordingProvider(ReviewProvider):
    def __init__(self, name: str, response: ReviewResult):
        self.name = name
        self._response = response
        self.last_request: ReviewRequest | None = None

    async def review(self, request: ReviewRequest) -> ReviewResult:
        self.last_request = request
        return self._response


def _make_result(
    *,
    summary: str = "ok",
    findings: list[ReviewFinding] | None = None,
    error_category: str = "",
) -> ReviewResult:
    return ReviewResult(
        request_id="req-pr",
        summary=summary,
        findings=findings or [],
        disposition="posted",
        error_category=error_category,
        backend="ollama",
        model="qwen2.5-coder:14b",
        usage=UsageEvent(
            timestamp=1.0,
            backend="ollama",
            model="qwen2.5-coder:14b",
            input_tokens=50,
            output_tokens=20,
        ),
    )


class _FakeGithub:
    """Stand-in for :class:`ReviewerGithubClient` — records calls + returns canned data."""

    def __init__(
        self,
        *,
        metadata: PRMetadata | None = None,
        diff: str = "diff --git a/f b/f\n@@ -1 +1 @@\n-old\n+new\n",
        submit_result: SubmittedReview | None = None,
        metadata_error: Exception | None = None,
        diff_error: Exception | None = None,
        submit_error: Exception | None = None,
        file_contents: dict[str, str] | None = None,
        file_content_error: Exception | None = None,
        current_head: str | None = None,
        author: str = "contributor",
        identity: str | None = "khonliang-reviewer[bot]",
        comparison_error: GithubClientError | None = None,
        head_recheck_error: GithubClientError | None = None,
    ):
        self._metadata = metadata or PRMetadata(
            repo="tolldog/example",
            number=42,
            title="Test PR",
            head_sha="abc123",
            head_ref="feat/x",
            base_ref="main",
            base_sha="base123",
            author=author,
        )
        self._current_head = current_head
        self._identity = identity
        self._comparison_error = comparison_error
        self._head_recheck_error = head_recheck_error
        self._metadata_fetches = 0
        self.comparison_refs: list[tuple[str, str]] = []
        self._diff = diff
        self._submit_result = submit_result or SubmittedReview(
            id=999, html_url="https://gh/tolldog/example/pull/42#pullrequestreview-999",
            body="", state="COMMENTED",
        )
        self._metadata_error = metadata_error
        self._diff_error = diff_error
        self._submit_error = submit_error
        self._file_contents = file_contents or {}
        self._file_content_error = file_content_error
        self.submit_calls: list[dict[str, Any]] = []
        self.file_fetches: list[tuple[str, str]] = []

    async def get_file_content(self, repo: str, path: str, ref: str) -> str:
        self.file_fetches.append((path, ref))
        if self._file_content_error is not None:
            raise self._file_content_error
        if path not in self._file_contents:
            raise GithubNotFoundError(f"get_file_content({repo}:{path}@{ref}): 404")
        return self._file_contents[path]

    async def get_pr_metadata(self, repo: str, pr_number: int) -> PRMetadata:
        if self._metadata_error is not None:
            raise self._metadata_error
        self._metadata_fetches += 1
        if self._metadata_fetches > 1:
            if self._head_recheck_error is not None:
                raise self._head_recheck_error
            if self._current_head is not None:
                return replace(self._metadata, head_sha=self._current_head)
        return self._metadata

    async def whoami(self) -> str | None:
        return self._identity

    async def get_comparison_diff(self, repo: str, base_sha: str, head_sha: str) -> str:
        self.comparison_refs.append((base_sha, head_sha))
        if self._comparison_error is not None:
            raise self._comparison_error
        return self._diff

    async def get_pr_diff(self, repo: str, pr_number: int) -> str:
        if self._diff_error is not None:
            raise self._diff_error
        return self._diff

    async def submit_review(
        self, repo: str, pr_number: int, *, body: str, comments, event, commit_sha=None
    ) -> SubmittedReview:
        if self._submit_error is not None:
            raise self._submit_error
        self.submit_calls.append(
            {
                "repo": repo,
                "pr_number": pr_number,
                "body": body,
                "comments": list(comments),
                "event": event,
                "commit_sha": commit_sha,
            }
        )
        return self._submit_result


def _make_harness(
    provider: _RecordingProvider,
    *,
    github: _FakeGithub | None = None,
    config_path: str = "",
) -> AgentTestHarness:
    # Register the fake under BOTH the explicit "ollama" name (for
    # caller-pinned backend tests) and the rule-table default backend
    # (tabbyapi since the fr_0e7ccff1 consolidation) so default-routed
    # reviews reach the recording fake either way.
    from reviewer.defaults import DEFAULT_REVIEWER_BACKEND

    selector = ProviderSelector(
        {"ollama": provider, DEFAULT_REVIEWER_BACKEND: provider},
        SelectorConfig(default_backend="ollama", default_model="qwen2.5-coder:14b"),
    )
    return AgentTestHarness(
        ReviewerAgent,
        selector=selector,
        github_client=github or _FakeGithub(),
        config_path=config_path,
    )


# ---------------------------------------------------------------------------
# review_pr happy paths
# ---------------------------------------------------------------------------


async def test_review_pr_fetches_reviews_and_posts():
    finding = ReviewFinding(
        severity="nit",
        title="Typo",
        body="'recieve' -> 'receive'",
        path="README.md",
        line=10,
    )
    provider = _RecordingProvider("ollama", _make_result(summary="one finding", findings=[finding]))
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr", {"repo": "tolldog/example", "pr_number": 42}
    )

    # provider saw the diff
    assert provider.last_request is not None
    assert "diff --git" in provider.last_request.content
    assert provider.last_request.kind == "pr_diff"
    assert provider.last_request.context["pr"]["number"] == 42
    # github submit was called with the formatted body + comments
    assert len(github.submit_calls) == 1
    call = github.submit_calls[0]
    assert call["repo"] == "tolldog/example"
    assert call["pr_number"] == 42
    assert call["event"] == "COMMENT"
    assert call["commit_sha"] == "abc123"
    assert len(call["comments"]) == 1
    assert call["comments"][0]["path"] == "README.md"
    # result includes the github section + pr metadata
    assert result["github"]["dry_run"] is False
    assert result["github"]["inline_comments_posted"] == 1
    assert result["github"]["review"]["id"] == 999
    assert result["pr"]["title"] == "Test PR"


async def test_review_pr_dry_run_does_not_post():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "dry_run": True},
    )

    assert github.submit_calls == []
    assert result["github"]["dry_run"] is True
    assert "body" in result["github"]
    assert "comments" in result["github"]


async def test_review_pr_honors_caller_backend_and_model_override():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    await harness.call(
        "review_pr",
        {
            "repo": "tolldog/example",
            "pr_number": 42,
            "backend": "ollama",
            "model": "kimi-k2.5:cloud",
        },
    )

    assert provider.last_request is not None
    assert provider.last_request.metadata["model"] == "kimi-k2.5:cloud"


async def test_review_pr_threads_pr_context_into_review_request():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub(
        metadata=PRMetadata(
            repo="tolldog/example",
            number=42,
            title="Refactor fetcher",
            labels=["refactor", "ready-to-review"],
            head_sha="deadbeef",
            head_ref="feat/refactor",
            base_ref="main",
            author="tolldog",
        )
    )
    harness = _make_harness(provider, github=github)

    await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    ctx = provider.last_request.context
    pr = ctx["pr"]
    assert pr["title"] == "Refactor fetcher"
    assert pr["labels"] == ["refactor", "ready-to-review"]
    assert pr["head_sha"] == "deadbeef"
    assert pr["author"] == "tolldog"


async def test_review_pr_custom_event_flag_threads_through():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "REQUEST_CHANGES"},
    )

    assert github.submit_calls[0]["event"] == "REQUEST_CHANGES"


async def test_review_pr_event_is_normalized_to_upper_case():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "comment"},
    )

    assert github.submit_calls[0]["event"] == "COMMENT"


async def test_review_pr_rejects_unsupported_event():
    """Typos + unsupported events fail with a structured bus error, not a 4xx."""
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "SHIPIT"},
    )

    assert "error" in result
    assert "event must be one of" in result["error"]
    assert "SHIPIT" in result["error"]
    # GitHub surface never touched
    assert github.submit_calls == []
    # Provider also not invoked (validation happens before the review)
    assert provider.last_request is None


async def test_review_pr_rejects_approve_event():
    """Without an explicit opt-in, keep rejecting APPROVE before reviewing."""
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "APPROVE"},
    )

    assert "error" in result
    assert result["error"] == (
        "event must be one of ['COMMENT', 'PENDING', 'REQUEST_CHANGES']; got 'APPROVE'"
    )
    assert result["event_requested"] == "APPROVE"
    assert result["event_submitted"] is None
    assert result["approve_blocked_reason"] == "approval_disabled"
    # Provider + GitHub never touched
    assert github.submit_calls == []
    assert provider.last_request is None


async def test_review_pr_auto_without_opt_in_comments_even_with_concern():
    provider = _RecordingProvider(
        "ollama",
        _make_result(findings=[ReviewFinding(severity="concern", title="Bug", body="Details")]),
    )
    github = _FakeGithub()
    result = await _make_harness(provider, github=github).call(
        "review_pr", {"repo": "tolldog/example", "pr_number": 42, "event": "AUTO"}
    )
    assert github.submit_calls[0]["event"] == result["event_submitted"] == "COMMENT"
    assert result["event_requested"] == "AUTO"
    assert result["approve_blocked_reason"] == "approval_disabled"


@pytest.mark.parametrize(
    ("requested", "severity", "threshold", "author", "head", "category", "expected", "reason"),
    [
        ("AUTO", None, "nit", "contributor", None, "", "APPROVE", None),
        ("APPROVE", None, "nit", "contributor", None, "", "APPROVE", None),
        ("AUTO", "comment", "comment", "contributor", None, "", "APPROVE", None),
        ("AUTO", "nit", "nit", "contributor", None, "", "APPROVE", None),
        ("AUTO", "concern", "nit", "contributor", None, "", "REQUEST_CHANGES", "findings_exceed_threshold"),
        ("APPROVE", "concern", "nit", "contributor", None, "", "COMMENT", "findings_exceed_threshold"),
        ("AUTO", None, "nit", "contributor", "new456", "", "COMMENT", "head_changed"),
        ("AUTO", None, "nit", "contributor", None, "parse_error", "COMMENT", "review_degraded"),
        ("APPROVE", None, "nit", "KHONLIANG-REVIEWER[bot]", None, "", "COMMENT", "self_authored"),
    ],
)
async def test_review_pr_opt_in_approval(
    tmp_path, requested, severity, threshold, author, head, category, expected, reason
):
    config = tmp_path / "reviewer.yaml"
    config.write_text(
        f"approval:\n  allow_approve: true\n  max_severity_for_approve: {threshold}\n",
        encoding="utf-8",
    )
    findings = [ReviewFinding(severity=severity, title="Finding", body="Details")] if severity else []
    provider = _RecordingProvider(
        "ollama", _make_result(findings=findings, error_category=category)
    )
    github = _FakeGithub(author=author, current_head=head)
    result = await _make_harness(provider, github=github, config_path=str(config)).call(
        "review_pr", {"repo": "tolldog/example", "pr_number": 42, "event": requested}
    )
    assert result["event_requested"] == requested
    assert result["event_submitted"] == expected
    assert result["approve_blocked_reason"] == reason
    (submission,) = github.submit_calls
    assert submission["event"] == expected
    if expected == "APPROVE":
        assert github.comparison_refs == [("base123", "abc123")]
        assert submission["commit_sha"] == "abc123"
    if reason == "head_changed":
        assert "PR head changed" in submission["body"]


async def _call_with_approval(tmp_path, github, provider, *, threshold="nit", **args):
    config = tmp_path / "approval.yaml"
    config.write_text(
        f"approval:\n  allow_approve: true\n  max_severity_for_approve: {threshold}\n",
        encoding="utf-8",
    )
    return await _make_harness(provider, github=github, config_path=str(config)).call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "AUTO", **args},
    )


@pytest.mark.parametrize(
    ("github_args", "reason"),
    [
        ({"comparison_error": GithubClientError("no comparison")}, "head_unavailable"),
        ({"head_recheck_error": GithubClientError("recheck failed")}, "head_unavailable"),
        ({"current_head": ""}, "head_unavailable"),
        ({"identity": None}, "identity_unavailable"),
        ({"diff": ""}, "review_degraded"),
    ],
)
async def test_review_pr_comments_when_approval_cannot_be_verified(tmp_path, github_args, reason):
    github = _FakeGithub(**github_args)
    provider = _RecordingProvider("ollama", _make_result())
    result = await _call_with_approval(tmp_path, github, provider)
    assert result["approve_blocked_reason"] == reason
    assert github.submit_calls[0]["event"] == result["event_submitted"] == "COMMENT"


async def test_review_pr_rejects_invalid_approval_threshold(tmp_path):
    github = _FakeGithub()
    provider = _RecordingProvider("ollama", _make_result())
    result = await _call_with_approval(tmp_path, github, provider, threshold="urgent")
    assert result["approve_blocked_reason"] == "invalid_approval_config"
    assert result["event_submitted"] is None
    assert provider.last_request is None
    assert github.submit_calls == []


@pytest.mark.parametrize("event", ["AUTO", "APPROVE"])
async def test_review_pr_preserves_hard_review_error_without_posting(tmp_path, event):
    github = _FakeGithub()
    provider = _RecordingProvider(
        "ollama", replace(_make_result(), error="Review model unavailable")
    )
    result = await _call_with_approval(tmp_path, github, provider, event=event)
    assert result["error"] == "Review model unavailable"
    assert result["approve_blocked_reason"] == "review_degraded"
    assert result["event_submitted"] is None
    assert github.submit_calls == []


@pytest.mark.parametrize("raw_severity", [{}, {"severity": ""}, {"severity": "urgent"}])
async def test_review_pr_blocks_invalid_severity_normalized_by_provider(tmp_path, raw_severity):
    from reviewer.providers.codex_cli import _parse_payload

    class _ParsedCodexProvider(_RecordingProvider):
        async def review(self, request):
            return _parse_payload(
                {"findings": [{"title": "Finding", "body": "Details", **raw_severity}]},
                request=request,
                model="gpt-test",
                started_wall=1.0,
                duration_ms=1,
            )

    github = _FakeGithub()
    result = await _call_with_approval(
        tmp_path, github, _ParsedCodexProvider("ollama", _make_result()), threshold="comment"
    )
    assert result["findings"][0]["severity"] == "comment"
    assert result["approve_blocked_reason"] == "findings_exceed_threshold"
    assert github.submit_calls[0]["event"] == result["event_submitted"] == "COMMENT"


async def test_review_pr_severity_floor_cannot_hide_a_finding_from_approval(tmp_path):
    github = _FakeGithub()
    provider = _RecordingProvider(
        "ollama",
        _make_result(findings=[
            ReviewFinding(severity="comment", title="Finding", body="Details"),
        ]),
    )
    result = await _call_with_approval(tmp_path, github, provider, severity_floor="concern")
    assert result["findings"] == []
    assert result["approve_blocked_reason"] == "findings_exceed_threshold"
    assert github.submit_calls[0]["event"] == result["event_submitted"] == "COMMENT"


async def test_review_pr_dry_run_previews_approval_without_rechecking_head(tmp_path):
    github = _FakeGithub(current_head="changed")
    provider = _RecordingProvider("ollama", _make_result())
    result = await _call_with_approval(tmp_path, github, provider, dry_run=True)
    assert result["github"]["event"] == "APPROVE"
    assert result["event_submitted"] is None
    assert result["approve_blocked_reason"] is None
    assert github.submit_calls == []


async def test_review_pr_partial_artifact_review_cannot_approve(tmp_path):
    config = tmp_path / "reviewer.yaml"
    config.write_text(
        "approval:\n  allow_approve: true\n  max_severity_for_approve: concern\n",
        encoding="utf-8",
    )
    github = _FakeGithub(diff="diff --git a/specs/missing.md b/specs/missing.md\n")
    provider = _RecordingProvider("ollama", _make_result())
    result = await _make_harness(provider, github=github, config_path=str(config)).call(
        "review_pr", {"repo": "tolldog/example", "pr_number": 42, "event": "AUTO"}
    )
    assert github.submit_calls[0]["event"] == result["event_submitted"] == "COMMENT"
    assert result["approve_blocked_reason"] == "review_degraded"


# ---------------------------------------------------------------------------
# review_pr error paths
# ---------------------------------------------------------------------------


async def test_review_pr_missing_repo_returns_error():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    result = await harness.call("review_pr", {"pr_number": 42})
    assert "error" in result
    assert "repo" in result["error"]


async def test_review_pr_missing_pr_number_returns_error():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    result = await harness.call("review_pr", {"repo": "tolldog/example"})
    assert "error" in result
    assert "pr_number" in result["error"]


async def test_review_pr_non_integer_pr_number_returns_error():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    result = await harness.call(
        "review_pr", {"repo": "tolldog/example", "pr_number": "abc"}
    )
    assert "error" in result


async def test_review_pr_non_positive_pr_number_returns_error():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    for bad in (0, -1):
        result = await harness.call(
            "review_pr", {"repo": "tolldog/example", "pr_number": bad}
        )
        assert "error" in result


async def test_review_pr_rejects_bool_pr_number():
    """`bool` subclasses `int`; True/False must NOT silently coerce to 1/0."""
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    for bad in (True, False):
        result = await harness.call(
            "review_pr", {"repo": "tolldog/example", "pr_number": bad}
        )
        assert "error" in result
        assert "boolean" in result["error"]
    assert provider.last_request is None


async def test_review_pr_rejects_non_bool_dry_run():
    """String "false" (or any non-bool) must NOT be truth-tested via bool()."""
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    for bad in ("false", "true", 0, 1, "yes", None):
        result = await harness.call(
            "review_pr",
            {"repo": "tolldog/example", "pr_number": 42, "dry_run": bad},
        )
        assert "error" in result
        assert "dry_run" in result["error"]
    assert provider.last_request is None
    assert github.submit_calls == []


async def test_review_pr_accepts_explicit_bool_dry_run():
    """Explicit True/False still work."""
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result_dry = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "dry_run": True},
    )
    assert result_dry["github"]["dry_run"] is True

    result_live = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "dry_run": False},
    )
    assert result_live["github"]["dry_run"] is False


async def test_review_pr_fetch_failure_returns_error():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub(
        metadata_error=GithubNotFoundError("get_pr_metadata(tolldog/x#42): 404 Not Found")
    )
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr", {"repo": "tolldog/x", "pr_number": 42}
    )

    assert "error" in result
    assert "github fetch failed" in result["error"]
    # provider never called
    assert provider.last_request is None


async def test_review_pr_submit_failure_returns_review_result_plus_error():
    """If posting fails, the caller still sees the review we generated."""
    finding = ReviewFinding(
        severity="nit",
        title="Typo",
        body="x",
        path="f.py",
        line=1,
    )
    provider = _RecordingProvider("ollama", _make_result(findings=[finding]))
    github = _FakeGithub(
        submit_error=GithubClientError("submit_review(x/y#42): 500 Internal Server Error")
    )
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr", {"repo": "tolldog/x", "pr_number": 42}
    )

    assert "error" in result
    assert "github post failed" in result["error"]
    # original review still observable
    assert result["summary"] == "ok"
    assert result["findings"][0]["title"] == "Typo"


# ---------------------------------------------------------------------------
# Skill registration
# ---------------------------------------------------------------------------


def test_review_pr_skill_registered():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    assert "review_pr" in harness.skill_names


def test_review_pr_skill_parameters_match_contract():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    skill = next(s for s in harness.skills if s.name == "review_pr")
    assert skill.parameters["repo"]["required"] is True
    assert skill.parameters["pr_number"]["required"] is True
    for optional in ("instructions", "backend", "model", "dry_run", "event"):
        assert skill.parameters[optional].get("required", False) is False


# ---------------------------------------------------------------------------
# B4: review_pr artifact routing (fr_reviewer_19c871ab)
# ---------------------------------------------------------------------------

from reviewer.agent import _diff_changed_paths, _is_artifact_pr_file  # noqa: E402


def test_diff_changed_paths_and_artifact_classification():
    diff = (
        "diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+x\n"
        "diff --git a/src/app.py b/src/app.py\n@@ -1 +1 @@\n+y\n"
    )
    assert _diff_changed_paths(diff) == ["specs/MS-B/spec.md", "src/app.py"]
    assert _is_artifact_pr_file("specs/MS-B/spec.md")
    assert _is_artifact_pr_file("a/b/specs/notes.md")
    assert not _is_artifact_pr_file("src/app.py")
    assert not _is_artifact_pr_file("README.md")  # not under specs/


def _make_artifact_harness(github, *, spec_findings=None):
    ollama = _RecordingProvider(
        "ollama", ReviewResult(request_id="r", summary="code", findings=[])
    )
    claude = _RecordingProvider(
        "claude_cli",
        ReviewResult(request_id="r", summary="spec review", findings=spec_findings or []),
    )
    from reviewer.defaults import DEFAULT_REVIEWER_BACKEND

    # Same default-backend alias as _make_harness: the code-diff half of a
    # mixed PR routes via the rule table (tabbyapi since fr_0e7ccff1), so
    # point that name at the "ollama" recording fake too.
    selector = ProviderSelector(
        {
            "ollama": ollama,
            DEFAULT_REVIEWER_BACKEND: ollama,
            "claude_cli": claude,
        },
        SelectorConfig(default_backend="ollama", default_model="qwen2.5-coder:14b"),
    )
    harness = AgentTestHarness(ReviewerAgent, selector=selector, github_client=github)
    return harness, ollama, claude


async def test_review_pr_docs_only_routes_to_artifact_pipeline():
    github = _FakeGithub(
        diff="diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n",
        file_contents={"specs/MS-B/spec.md": "# MS-B Spec\n\nAcceptance: it works."},
    )
    spec_findings = [
        ReviewFinding(
            severity="concern", title="Acceptance untestable",
            body="no observable signal", section="§Acceptance",
        )
    ]
    harness, ollama, claude = _make_artifact_harness(github, spec_findings=spec_findings)

    await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    # spec routed to the artifact pipeline (claude), full file fetched at head
    assert claude.last_request is not None
    assert claude.last_request.kind == "spec"
    assert ollama.last_request is None  # no code diff
    assert github.file_fetches == [("specs/MS-B/spec.md", "abc123")]
    # finding is title-prefixed with the file and posted
    assert github.submit_calls, "review was not posted"
    assert "[specs/MS-B/spec.md]" in github.submit_calls[0]["body"]
    assert "Acceptance untestable" in github.submit_calls[0]["body"]


async def test_review_pr_mixed_routes_per_file():
    # fr_reviewer_f6afdca9: a mixed PR routes per-file — code via the diff
    # pipeline (spec excluded from that diff), spec via the artifact pipeline.
    github = _FakeGithub(
        diff=(
            "diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n"
            "diff --git a/src/app.py b/src/app.py\n@@ -1 +1 @@\n+code\n"
        ),
        file_contents={"specs/MS-B/spec.md": "# MS-B Spec\n\nbody"},
    )
    harness, ollama, claude = _make_artifact_harness(github)

    await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    # code file -> diff pipeline (ollama); the spec section is excluded from it
    assert ollama.last_request is not None
    assert ollama.last_request.kind == "pr_diff"
    assert "src/app.py" in ollama.last_request.content
    assert "specs/MS-B/spec.md" not in ollama.last_request.content
    # spec file -> artifact pipeline (claude), fetched whole at head
    assert claude.last_request is not None
    assert claude.last_request.kind == "spec"
    assert github.file_fetches == [("specs/MS-B/spec.md", "abc123")]


def test_split_diff_excluding():
    from reviewer.agent import _split_diff_excluding

    diff = (
        "diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n"
        "diff --git a/src/app.py b/src/app.py\n@@ -1 +1 @@\n+code\n"
    )
    code_only = _split_diff_excluding(diff, {"specs/MS-B/spec.md"})
    assert "src/app.py" in code_only
    assert "specs/MS-B/spec.md" not in code_only
    assert code_only.endswith("+code\n")
    # empty exclude set returns the diff unchanged
    assert _split_diff_excluding(diff, set()) == diff


def test_merge_review_results():
    from reviewer.agent import _merge_review_results

    a = {
        "summary": "code", "findings": [{"title": "x"}],
        "backend": "ollama", "model": "qwen", "usage": {"input_tokens": 5},
    }
    b = {"summary": "spec", "findings": [{"title": "y"}, {"title": "z"}],
         "backend": "", "model": ""}
    merged = _merge_review_results(a, b)
    assert merged["summary"] == "code | spec"
    assert [f["title"] for f in merged["findings"]] == ["x", "y", "z"]
    assert merged["error"] == ""
    # provider identity + usage carried from the first result that has them
    assert merged["backend"] == "ollama"
    assert merged["model"] == "qwen"
    assert merged["usage"] == {"input_tokens": 5}


async def test_review_pr_artifact_fetch_error_is_comment_not_fatal():
    github = _FakeGithub(
        diff="diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n",
        file_content_error=GithubClientError("get_file_content: 500"),
    )
    harness, ollama, claude = _make_artifact_harness(github)

    res = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert not res.get("error")
    assert github.submit_calls, "review still posts"
    body = github.submit_calls[0]["body"]
    assert "[specs/MS-B/spec.md]" in body and "could not fetch" in body


async def test_review_pr_artifact_review_raise_is_comment_not_fatal(monkeypatch):
    # If the per-file artifact review *raises* (not just returns an error dict),
    # review_pr must still post — one bad file can't fail the whole PR review.
    github = _FakeGithub(
        diff="diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n",
        file_contents={"specs/MS-B/spec.md": "# Spec\n\nbody"},
    )
    harness, ollama, claude = _make_artifact_harness(github)

    async def _boom(args):
        raise RuntimeError("kaboom in review_artifact")

    monkeypatch.setattr(harness.agent, "handle_review_artifact", _boom)
    res = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert not res.get("error")
    assert github.submit_calls, "review still posts"
    body = github.submit_calls[0]["body"]
    assert "[specs/MS-B/spec.md]" in body and "raised" in body


# ---------------------------------------------------------------------------
# scoring_mode forwarding (fr_khonliang-reviewer_a585ea3d PR C)
# ---------------------------------------------------------------------------


def test_review_pr_scoring_mode_declared_not_verdict_probe():
    """review_pr gains ``scoring_mode`` (deferred from PR B) but deliberately
    NOT ``verdict_probe`` — minimal surface, probe stays on review_text/diff."""
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)
    skill = next(s for s in harness.skills if s.name == "review_pr")
    assert skill.parameters["scoring_mode"]["type"] == "string"
    assert skill.parameters["scoring_mode"].get("default") == "holistic"
    assert "verdict_probe" not in skill.parameters


async def test_review_pr_forwards_scoring_mode_to_diff_review():
    """scoring_mode='binary_questions' reaches the internal review_text pass:
    the provider request carries the reserved binary flag and the returned
    result surfaces the provider's verdicts."""
    from khonliang_reviewer import Verdict

    response = _make_result(summary="reviewed")
    response.verdicts = [
        Verdict(
            dimension="correctness",
            question="Is it correct?",
            answer=True,
            explanation="yes",
        )
    ]
    provider = _RecordingProvider("ollama", response)
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {
            "repo": "tolldog/example",
            "pr_number": 42,
            "scoring_mode": "binary_questions",
            "dry_run": True,
        },
    )

    assert provider.last_request is not None
    assert provider.last_request.metadata.get("_khonliang_binary_questions") is True
    assert not result.get("error")
    assert len(result["verdicts"]) == 1
    assert result["verdicts"][0]["dimension"] == "correctness"


async def test_review_pr_default_scoring_mode_stays_holistic():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)

    await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "dry_run": True},
    )

    assert provider.last_request is not None
    assert "_khonliang_binary_questions" not in provider.last_request.metadata


async def test_review_pr_unknown_scoring_mode_propagates_error():
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider)

    result = await harness.call(
        "review_pr",
        {
            "repo": "tolldog/example",
            "pr_number": 42,
            "scoring_mode": "bogus",
            "dry_run": True,
        },
    )

    assert "error" in result
    assert "scoring_mode" in result["error"]
    assert provider.last_request is None


def test_merge_review_results_carries_verdicts_from_first_bearing_part():
    """Mixed-PR merge: only the diff pipeline emits verdicts, so the merge
    carries them from the first result that has them instead of dropping
    them (fr_khonliang-reviewer_a585ea3d PR C)."""
    from reviewer.agent import _merge_review_results

    verdicts = [
        {"dimension": "correctness", "question": "q", "answer": True,
         "explanation": "e"}
    ]
    code = {"summary": "code", "findings": [], "verdicts": verdicts}
    spec = {"summary": "spec", "findings": []}
    merged = _merge_review_results(code, spec)
    assert merged["verdicts"] == verdicts
    # absent everywhere -> absent in the merge (holistic shape unchanged)
    assert "verdicts" not in _merge_review_results(spec, {"summary": "s2", "findings": []})
