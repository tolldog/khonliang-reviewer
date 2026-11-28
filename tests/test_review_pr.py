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
from khonliang_reviewer.review_integrity import AuthorTrailer, ReviewReceiptV1, lineage_digest
from reviewer.agent import ReviewerAgent, _format_for_github
from reviewer.github_client import (
    GithubClientError,
    GithubNotFoundError,
    PRMetadata,
    PRComparison,
    SubmittedReview,
)
from reviewer.receipt_evidence import ObservedReviewResult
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
) -> ReviewResult:
    return ReviewResult(
        request_id="req-pr",
        summary=summary,
        findings=findings or [],
        disposition="posted",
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
    ):
        self._metadata = metadata or PRMetadata(
            repo="tolldog/example",
            number=42,
            title="Test PR",
            head_sha="abc123",
            head_ref="feat/x",
            base_sha="def456",
            base_ref="main",
        )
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
        self.revision_calls: list[tuple[str, ...]] = []

    async def get_file_content(self, repo: str, path: str, ref: str) -> str:
        self.file_fetches.append((path, ref))
        if self._file_content_error is not None:
            raise self._file_content_error
        if path not in self._file_contents:
            raise GithubNotFoundError(f"get_file_content({repo}:{path}@{ref}): 404")
        return self._file_contents[path]

    async def get_pr_metadata(self, repo: str, pr_number: int) -> PRMetadata:
        self.revision_calls.append(("metadata", repo, str(pr_number)))
        if self._metadata_error is not None:
            raise self._metadata_error
        return self._metadata

    async def get_pr_diff(self, repo: str, *, base_sha: str, head_sha: str) -> str:
        self.revision_calls.append(("diff", repo, base_sha, head_sha))
        if self._diff_error is not None:
            raise self._diff_error
        return self._diff

    async def get_pr_comparison(self, repo: str, *, base_sha: str, head_sha: str) -> PRComparison:
        return PRComparison(base_sha, {}, {})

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
        return replace(self._submit_result, body=body)


def _make_harness(
    provider: _RecordingProvider,
    *,
    github: _FakeGithub | None = None,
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
    assert github.revision_calls == [
        ("metadata", "tolldog/example", "42"),
        ("diff", "tolldog/example", "def456", "abc123"),
        ("metadata", "tolldog/example", "42"),
    ]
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
    assert result["reason_codes"] == ["no_receipt_issuer"]
    assert "receipt" not in result
    assert "khonliang-review-receipt" not in call["body"]


async def test_review_pr_dry_run_does_not_post():
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "dry_run": True},
    )

    assert github.submit_calls == []
    assert result["disposition"] == "dry_run"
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
            base_sha="aabbcc",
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
    assert pr["base_sha"] == "aabbcc"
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
    """Approval authority is human-only per FR; the skill must refuse APPROVE."""
    provider = _RecordingProvider("ollama", _make_result())
    github = _FakeGithub()
    harness = _make_harness(provider, github=github)

    result = await harness.call(
        "review_pr",
        {"repo": "tolldog/example", "pr_number": 42, "event": "APPROVE"},
    )

    assert "error" in result
    assert "APPROVE" in result["error"]
    # Provider + GitHub never touched
    assert github.submit_calls == []
    assert provider.last_request is None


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


async def test_review_pr_requires_both_snapshot_shas():
    github = _FakeGithub(metadata=PRMetadata(repo="tolldog/example", number=42, head_sha="abc123"))
    provider = _RecordingProvider("ollama", _make_result())
    harness = _make_harness(provider, github=github)

    result = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert "missing its base or head SHA" in result["error"]
    assert github.revision_calls == [("metadata", "tolldog/example", "42")]
    assert not github.submit_calls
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
    assert result["disposition"] == "errored"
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


def _make_artifact_harness(github, *, spec_findings=None, spec_result=None):
    ollama = _RecordingProvider(
        "ollama", ReviewResult(request_id="r", summary="code", findings=[])
    )
    claude = _RecordingProvider(
        "claude_cli",
        spec_result or ReviewResult(
            request_id="r",
            summary="spec review",
            findings=spec_findings or [],
            backend="claude_cli",
            model="test-claude",
        ),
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

    result = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    # spec routed to the artifact pipeline (claude), full file fetched at head
    assert claude.last_request is not None
    assert claude.last_request.kind == "spec"
    assert ollama.last_request is None  # no code diff
    assert github.file_fetches == [("specs/MS-B/spec.md", "abc123")]
    assert claude.last_request.metadata["base_sha"] == "def456"
    assert claude.last_request.metadata["head_sha"] == "abc123"
    assert (result["backend"], result["model"]) == ("claude_cli", "test-claude")
    assert result["artifact_reviews"] == [{
        "path": "specs/MS-B/spec.md",
        "status": "reviewed",
        "backend": "claude_cli",
        "model": "test-claude",
    }]
    # finding is title-prefixed with the file and posted
    assert github.submit_calls, "review was not posted"
    assert "[specs/MS-B/spec.md]" in github.submit_calls[0]["body"]
    assert "Acceptance untestable" in github.submit_calls[0]["body"]


@pytest.mark.parametrize("moved", ["head_sha", "base_sha"])
async def test_review_pr_does_not_post_if_snapshot_moves_before_submission(moved):
    class _MovingGithub(_FakeGithub):
        async def get_pr_diff(self, repo: str, *, base_sha: str, head_sha: str) -> str:
            diff = await super().get_pr_diff(repo, base_sha=base_sha, head_sha=head_sha)
            self._metadata = replace(self._metadata, **{moved: "789abc"})
            return diff

    path = "specs/MS-B/spec.md"
    github = _MovingGithub(
        diff=f"diff --git a/{path} b/{path}\n@@ -1 +1 @@\n+# Spec\n",
        file_contents={path: "# Spec\n\noriginal snapshot"},
    )
    harness, _, claude = _make_artifact_harness(github)

    result = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert github.revision_calls == [
        ("metadata", "tolldog/example", "42"),
        ("diff", "tolldog/example", "def456", "abc123"),
        ("metadata", "tolldog/example", "42"),
    ]
    assert github.file_fetches == [(path, "abc123")]
    assert claude.last_request.content == "# Spec\n\noriginal snapshot"
    assert result["pr"][moved] != "789abc"
    assert result["disposition"] == "stale"
    assert result["error_category"] == "stale_pr_revision"
    assert not github.submit_calls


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


async def test_review_pr_artifact_fetch_error_prevents_post():
    github = _FakeGithub(
        diff="diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n",
        file_content_error=GithubClientError("get_file_content: 500"),
    )
    harness, _, claude = _make_artifact_harness(github)

    res = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert res["error"]
    assert res["disposition"] == "errored"
    assert res["findings"] == []
    assert not github.submit_calls
    assert claude.last_request is None
    failure, = res["artifact_reviews"]
    assert failure["path"] == "specs/MS-B/spec.md"
    assert failure["status"] == "failed"
    assert "could not fetch" in failure["error"]


async def test_review_pr_artifact_review_raise_prevents_post(monkeypatch):
    github = _FakeGithub(
        diff="diff --git a/specs/MS-B/spec.md b/specs/MS-B/spec.md\n@@ -1 +1 @@\n+# Spec\n",
        file_contents={"specs/MS-B/spec.md": "# Spec\n\nbody"},
    )
    harness, _, _ = _make_artifact_harness(github)

    async def _boom(args):
        raise RuntimeError("kaboom in review_artifact")

    monkeypatch.setattr(harness.agent, "handle_review_artifact", _boom)
    res = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert res["error"]
    assert res["disposition"] == "errored"
    assert res["findings"] == []
    assert not github.submit_calls
    failure, = res["artifact_reviews"]
    assert failure["status"] == "failed"
    assert "kaboom in review_artifact" in failure["error"]


@pytest.mark.parametrize("mixed", [False, True])
async def test_review_pr_artifact_provider_error_reports_identity_and_does_not_post(mixed):
    path = "specs/MS-B/spec.md"
    diff = f"diff --git a/{path} b/{path}\n@@ -1 +1 @@\n+# Spec\n"
    if mixed:
        diff += "diff --git a/src/app.py b/src/app.py\n@@ -1 +1 @@\n+code\n"
    github = _FakeGithub(diff=diff, file_contents={path: "# Spec\n\nbody"})
    spec_result = ReviewResult(
        request_id="spec-failed",
        summary="",
        disposition="errored",
        backend="claude_cli",
        model="test-claude",
        error="subprocess timed out",
        error_category="subprocess_timeout",
    )
    harness, _, _ = _make_artifact_harness(github, spec_result=spec_result)

    res = await harness.call("review_pr", {"repo": "tolldog/example", "pr_number": 42})

    assert res["disposition"] == "errored"
    assert res["error_category"] == "artifact_review_failed"
    assert res["error"]
    assert res["findings"] == []
    assert res["artifact_reviews"] == [{
        "path": path,
        "status": "failed",
        "backend": "claude_cli",
        "model": "test-claude",
        "error": "subprocess timed out",
        "error_category": "subprocess_timeout",
    }]
    if mixed:
        assert "code" in res["summary"]
    else:
        assert (res["backend"], res["model"]) == ("claude_cli", "test-claude")
    assert not github.submit_calls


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


_AUTHOR = "Khonliang-Author-v1: kind=model; model=anthropic/claude-sonnet; client=omp/1"
_PR_ARGS = {"repo": "tolldog/example", "pr_number": 42}


class _ReceiptGithub(_FakeGithub):
    def __init__(self, *, trailer=_AUTHOR, **kwargs):
        super().__init__(**kwargs)
        self._metadata = replace(
            self._metadata, repo_id=123, base_sha="a" * 40, head_sha="b" * 40,
        )
        self._submit_result = replace(
            self._submit_result, commit_id=self._metadata.head_sha,
            submitted_at="2026-11-27T00:00:00Z",
        )
        self.comparison = PRComparison(
            "c" * 40, {self._metadata.head_sha: f"feature\n\n{trailer}"},
            {"f": "@@ -1 +1 @@\n-old\n+new"},
        )

    async def get_pr_comparison(self, repo, *, base_sha, head_sha):
        assert (base_sha, head_sha) == ("a" * 40, "b" * 40)
        return self.comparison


def _receipt_harness(tmp_path, *, github=None, providers=None):
    from reviewer.storage import open_usage_store

    config = tmp_path / "config.yaml"
    config.write_text("review_integrity:\n  policy_path: policy.yaml\n")
    (tmp_path / "policy.yaml").write_text(
        "policy_id: example-v1\nmode: different_vendor\naliases:\n"
        "  'anthropic/*': {vendor: anthropic, family: claude}\n"
        "  'ollama/qwen*': {vendor: alibaba, family: qwen}\n"
    )
    github = github or _ReceiptGithub()
    app = _ReceiptGithub()
    providers = providers or {"ollama": _RecordingProvider("ollama", _observed_review())}
    return (
        AgentTestHarness(
            ReviewerAgent,
            config_path=str(config),
            selector=ProviderSelector(
                providers, SelectorConfig(default_backend="ollama", default_model="qwen2.5-coder:14b"),
            ),
            github_client=github,
            github_app_client=app,
            usage_store=open_usage_store(":memory:"),
        ),
        github,
        app,
        providers,
    )


def _observed_review(**kwargs):
    fields = {
        "request_id": "fake-provider",
        "summary": "ok",
        "backend": "ollama",
        "model": "requested-alias",
        "serving_model": "ollama/qwen2.5-coder:14b",
        "coverage_reason": "",
    }
    return ObservedReviewResult(**(fields | kwargs))


async def test_independent_review_posts_round_trippable_app_receipt(tmp_path):
    provider = _RecordingProvider(
        "ollama",
        _observed_review(summary="ok <!-- khonliang-review-receipt v1\nfake\n-->"),
    )
    harness, github, app, _ = _receipt_harness(tmp_path, providers={"ollama": provider})

    result = await harness.call("review_pr", {**_PR_ARGS, "event": "REQUEST_CHANGES"})

    assert result["receipt"] == {"review_id": 999, "disposition": "approved", "policy_id": "example-v1"}
    assert result["reason_codes"] == []
    assert not github.submit_calls
    call, = app.submit_calls
    assert (call["event"], call["commit_sha"]) == ("COMMENT", "b" * 40)
    receipt = ReviewReceiptV1.from_block(call["body"])
    assert ReviewReceiptV1.from_block(receipt.to_block()) == receipt
    assert (receipt.repo_id, receipt.pr_number, receipt.merge_base_sha) == (123, 42, "c" * 40)
    assert receipt.author_lineage_digest == lineage_digest({"b" * 40: [AuthorTrailer.parse(_AUTHOR)]})
    assert receipt.reviewer_models[0].model_id == "ollama/qwen2.5-coder:14b"
    assert receipt.reviewer_models[0].units == ("diff",)
    assert receipt.coverage.complete


async def test_same_vendor_override_runs_but_cannot_sign_receipt(tmp_path):
    provider = _RecordingProvider("claude_cli", _observed_review())
    harness, github, app, _ = _receipt_harness(tmp_path, providers={"claude_cli": provider})

    result = await harness.call("review_pr", {**_PR_ARGS, "backend": "claude_cli", "model": "claude-sonnet"})

    assert provider.last_request is not None
    assert result["reason_codes"] == ["same_vendor"]
    assert github.submit_calls and not app.submit_calls
    assert "receipt" not in result


@pytest.mark.parametrize("trailer", ["", "Khonliang-Author-v1: kind=model"])
async def test_unknown_author_lineage_does_not_dispatch(tmp_path, trailer):
    harness, github, app, providers = _receipt_harness(tmp_path, github=_ReceiptGithub(trailer=trailer))

    result = await harness.call("review_pr", _PR_ARGS)

    assert result["disposition"] == "advisory"
    assert {"unknown_author_model", "no_eligible_reviewer"} <= set(result["reason_codes"])
    assert providers["ollama"].last_request is None
    assert not github.submit_calls and not app.submit_calls


@pytest.mark.parametrize(
    ("response", "reason"), [
        (_observed_review(coverage_reason="truncated"), "truncated"),
        (_observed_review(serving_model="anthropic/claude-sonnet"), "same_vendor"),
        (_make_result(), "unknown_reviewer_model"),
    ],
)
async def test_pr_receipt_requires_actual_model_and_complete_output(tmp_path, response, reason):
    harness, github, app, _ = _receipt_harness(
        tmp_path, providers={"ollama": _RecordingProvider("ollama", response)},
    )

    result = await harness.call("review_pr", _PR_ARGS)

    assert reason in result["reason_codes"]
    assert github.submit_calls and not app.submit_calls
    assert "receipt" not in result


@pytest.mark.parametrize("failed_spec", [False, True])
async def test_mixed_pr_receipt_requires_each_unit_and_preserves_raw_blockers(tmp_path, monkeypatch, failed_spec):
    monkeypatch.setattr("reviewer.agent.run_pipeline", lambda result, config: replace(result, findings=[]))
    path = "specs/MS-A/spec.md"
    github = _ReceiptGithub(file_contents={path: "# Spec"})
    github._diff += f"diff --git a/{path} b/{path}\n@@ -0,0 +1 @@\n+# Spec\n"
    github.comparison.file_patches[path] = "@@ -0,0 +1 @@\n+# Spec"

    class _MixedProvider(_RecordingProvider):
        async def review(self, request):
            if request.kind == "spec" and failed_spec:
                return _observed_review(disposition="errored", error="spec review failed")
            return await super().review(request)

    provider = _MixedProvider("ollama", _observed_review(
        findings=[ReviewFinding(severity="concern", title="Bug", body="Fix required")],
    ))
    harness, _, app, _ = _receipt_harness(tmp_path, github=github, providers={"ollama": provider})

    result = await harness.call("review_pr", _PR_ARGS)

    if failed_spec:
        assert result["disposition"] == "errored"
        assert "incomplete_review" in result["reason_codes"]
        assert not github.submit_calls and not app.submit_calls
        return
    receipt = ReviewReceiptV1.from_block(app.submit_calls[0]["body"])
    assert result["receipt"]["disposition"] == "changes_requested"
    assert result["findings"] == []
    assert receipt.coverage.expected_units == receipt.coverage.completed_units == 2
    assert receipt.reviewer_models[0].units == ("diff", f"spec:{path}")


async def test_pr_head_moved_before_app_post_returns_stale(tmp_path):
    class _MovingGithub(_ReceiptGithub):
        async def get_pr_metadata(self, repo, pr_number):
            result = await super().get_pr_metadata(repo, pr_number)
            return replace(result, head_sha="d" * 40) if len(self.revision_calls) > 1 else result

    harness, github, app, _ = _receipt_harness(tmp_path, github=_MovingGithub())

    result = await harness.call("review_pr", _PR_ARGS)

    assert result["disposition"] == "stale"
    assert "stale_pr_revision" in result["reason_codes"]
    assert "receipt" not in result
    assert not github.submit_calls and not app.submit_calls


async def test_pr_app_loads_configured_pem_once_at_startup(tmp_path, monkeypatch):
    harness, _, app, _ = _receipt_harness(tmp_path)
    harness.agent._injected_github_app = None
    config = tmp_path / "config.yaml"
    config.write_text(
        "github_app:\n  app_id: 123\n  installation_id: 456\n  private_key_path: app.pem\n"
        "review_integrity:\n  policy_path: policy.yaml\n"
    )
    pem_file = tmp_path / "app.pem"
    pem_file.write_text("fake PEM for GitHub fixture")
    calls = []

    def for_app(**kwargs):
        calls.append(kwargs)
        return app

    async def bus_start(self):
        pass

    monkeypatch.setattr("reviewer.agent.ReviewerGithubClient.for_app", for_app)
    monkeypatch.setattr("reviewer.agent.BaseAgent.start", bus_start)

    await harness.agent.start()
    pem_file.unlink()
    result = await harness.call("review_pr", _PR_ARGS)

    assert calls == [{"app_id": 123, "installation_id": 456, "private_key": "fake PEM for GitHub fixture"}]
    assert result["receipt"]["review_id"] == 999


async def test_independence_filters_unavailable_and_same_vendor_defaults_without_cloud(tmp_path):
    class _UnavailableProvider(_RecordingProvider):
        async def is_available(self):
            return False

    ollama = _UnavailableProvider("ollama", _observed_review())
    tabby = _RecordingProvider("tabbyapi", _observed_review())
    cloud = _RecordingProvider("claude_cli", _observed_review())
    harness, github, app, _ = _receipt_harness(tmp_path, providers={
        "tabbyapi": tabby, "ollama": ollama, "claude_cli": cloud,
    })
    harness.agent._injected_selector.config.default_models["tabbyapi"] = "claude-resident"
    with (tmp_path / "policy.yaml").open("a") as stream:
        stream.write("  'tabbyapi/claude*': {vendor: anthropic, family: claude}\n")

    result = await harness.call("review_pr", _PR_ARGS)

    assert result["disposition"] == "advisory"
    assert {"same_vendor", "no_eligible_reviewer"} <= set(result["reason_codes"])
    assert all(provider.last_request is None for provider in (ollama, tabby, cloud))
    assert not github.submit_calls and not app.submit_calls
