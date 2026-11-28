"""Reviewer artifact behavior against a fake typed Store client."""

from __future__ import annotations

import hashlib
import json
import sys
from unittest.mock import AsyncMock, call

import pytest

import reviewer.agent as reviewer_agent
from tests.test_agent_skills import (
    _RecordingProvider,
    _full_verdicts,
    _make_harness,
    _make_result,
    _probe_harness,
)

store_client = pytest.importorskip("khonliang_bus.store_client")


@pytest.fixture
def enable_store(monkeypatch, tmp_path):
    def enable(harness):
        config_path = tmp_path / "reviewer.yaml"
        config_path.write_text("artifacts:\n  backend: store\n", encoding="utf-8")
        harness.agent.config_path = str(config_path)
        harness.agent.agent_id = "reviewer-primary"
        fake = AsyncMock(spec=store_client.StoreClient)
        monkeypatch.setattr(store_client, "StoreClient", lambda requester: fake)
        monkeypatch.setattr(harness.agent, "_store_request", AsyncMock(side_effect=AssertionError("legacy route")))
        return fake

    return enable


def _pages(artifact_id, text, split):
    raw = text.encode("utf-8")
    metadata = {
        "id": artifact_id,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }
    return [
        {"artifact": metadata, "text": text[:split], "truncated": True},
        {"artifact": metadata, "text": text[split:], "truncated": False},
    ]


async def test_store_review_reads_full_source_and_persists_with_atomic_hold(enable_store):
    provider = _RecordingProvider("ollama", _make_result(backend="ollama"))
    harness = _make_harness({"ollama": provider})
    store = enable_store(harness)
    body = "Café ☕: policy and remaining text"
    store.artifact_get.side_effect = _pages("art_existing", body, 6)
    store.artifact_create.return_value = {"id": "art_store_allocated"}

    result = await harness.call(
        "review_artifact", {"kind": "fr", "project": "p", "artifact_id": "art_existing"},
    )

    assert provider.last_request.content == body
    assert store.artifact_get.await_args_list == [
        call("art_existing", offset=0, max_chars=20_000),
        call("art_existing", offset=6, max_chars=20_000),
    ]
    assert result["review_artifact_id"] == "art_store_allocated"
    store.artifact_create.assert_awaited_once()
    args = store.artifact_create.await_args.kwargs
    assert args["kind"] == "reviewer_artifact_review"
    assert args["metadata"] == {"review_kind": "fr", "project": "p"}
    assert args["hold"]["holder"] == "reviewer-primary:review-history"
    assert "id" not in args
    assert "review_artifact_id" not in json.loads(args["content"])
    store.artifact_hold.assert_not_awaited()


@pytest.mark.parametrize(
    "failure, error_category",
    [
        ("outage", "store_unavailable"),
        ("missing", "store_not_found"),
        ("zero_progress", "artifact_read_incomplete"),
        ("short_final_page", "artifact_read_incomplete"),
        ("wrong_digest", "artifact_read_incomplete"),
        ("changed_artifact", "artifact_read_incomplete"),
    ],
)
async def test_store_review_rejects_incomplete_source(enable_store, failure, error_category):
    provider = _RecordingProvider("ollama", _make_result(backend="ollama"))
    harness = _make_harness({"ollama": provider})
    store = enable_store(harness)
    first, last = _pages("art_existing", "prefix suffix", 6)
    if failure == "outage":
        last = store_client.StoreUnavailable("lost second page")
    elif failure == "missing":
        last = store_client.StoreNotFound("artifact not found")
    elif failure == "zero_progress":
        last = {**last, "text": "", "truncated": True}
    elif failure == "short_final_page":
        last = {**last, "text": ""}
    elif failure == "wrong_digest":
        last = {**last, "text": " badbad"}
    else:
        last = {**last, "artifact": {**last["artifact"], "sha256": "changed"}}
    store.artifact_get.side_effect = [first, last]

    result = await harness.call(
        "review_artifact", {"kind": "fr", "project": "p", "artifact_id": "art_existing"},
    )
    assert result["disposition"] == "errored"
    assert result["coverage"] == "incomplete"
    assert result["error_category"] == error_category
    assert result["artifact_id"] == "art_existing"
    assert provider.last_request is None
    store.artifact_create.assert_not_awaited()


async def test_store_review_write_error_keeps_review_without_reference(enable_store):
    harness = _make_harness()
    store = enable_store(harness)
    store.artifact_create.side_effect = store_client.StoreCapacity("capacity exhausted")

    result = await harness.call("review_artifact", {"kind": "fr", "project": "p", "content": "body"})
    assert result["disposition"] == "posted"
    assert result["persistence_error"]["error_category"] == "store_capacity"
    assert "review_artifact_id" not in result
    store.artifact_create.assert_awaited_once()
    store.artifact_hold.assert_not_awaited()


async def test_store_get_review_verifies_all_pages_before_parsing(enable_store):
    harness = _make_harness()
    store = enable_store(harness)
    payload = {"summary": "Résumé ☕", "findings": []}
    store.artifact_get.side_effect = _pages("art_legacy_review", json.dumps(payload, ensure_ascii=False), 18)

    result = await harness.call("get_review", {"review_artifact_id": "art_legacy_review"})
    assert result["review"] == payload
    assert result["raw"] is None
    assert result["truncated"] is False
    assert result["artifact"]["id"] == "art_legacy_review"
    assert store.artifact_get.await_count == 2

    store.artifact_get.side_effect = store_client.StoreNotFound("artifact not found")
    result = await harness.call("get_review", {"review_artifact_id": "art_unknown"})
    assert result["error_category"] == "store_not_found"
    assert "review" not in result


async def test_store_list_reviews_preserves_filters_and_errors(enable_store, monkeypatch):
    harness = _make_harness()
    store = enable_store(harness)
    monkeypatch.setattr(reviewer_agent.time, "time", lambda: 200_000)
    store.artifact_list.return_value = {
        "artifacts": [{"id": "art_legacy_review", "metadata": {"project": "p"}}],
    }

    result = await harness.call("list_reviews", {"project": "p", "since_days": 1, "limit": 3})
    assert result["count"] == 1
    assert result["reviews"][0]["review_artifact_id"] == "art_legacy_review"
    store.artifact_list.assert_awaited_once_with(
        kind="reviewer_artifact_review", limit=3, metadata={"project": "p"}, since=113_600,
    )
    store.artifact_holds.assert_not_awaited()

    store.artifact_list.side_effect = store_client.StoreUnavailable("store offline")
    result = await harness.call("list_reviews", {})
    assert result["error_category"] == "store_unavailable"
    assert "reviews" not in result


@pytest.mark.parametrize("create_fails", [False, True])
async def test_store_verdict_probe_is_advisory_and_uses_atomic_hold(enable_store, create_fails):
    harness, _, _ = _probe_harness(_full_verdicts(lambda _: True), _full_verdicts(lambda _: False))
    store = enable_store(harness)
    if create_fails:
        store.artifact_create.side_effect = store_client.StoreConflict("hold conflict")
    else:
        store.artifact_create.return_value = {"id": "art_disagreement"}

    result = await harness.call("review_text", {
        "kind": "pr_diff", "content": "x", "scoring_mode": "binary_questions",
        "verdict_probe": "claude_cli:probe-model",
    })
    assert result["disposition"] == "posted"
    assert result["verdicts"] and all(v["answer"] is True for v in result["verdicts"])
    if create_fails:
        assert result["verdict_probe_error"]["error_category"] == "store_conflict"
    else:
        assert "verdict_probe_error" not in result
    store.artifact_create.assert_awaited_once()
    create = store.artifact_create.await_args.kwargs
    assert create["kind"] == "reviewer_verdict_disagreement"
    assert create["hold"]["holder"] == "reviewer-primary:verdict-disagreement"
    store.artifact_hold.assert_not_awaited()


def test_store_operator_backfill_reports_each_failure_and_continues(enable_store, monkeypatch, tmp_path, capsys):
    harness = _make_harness()
    store = enable_store(harness)
    target = tmp_path / "artifact-ids.txt"
    target.write_text("art_review\nart_missing\nart_other\nart_disagreement\nart_review\n", encoding="utf-8")
    store.artifact_metadata.side_effect = [
        {"kind": "reviewer_artifact_review"},
        store_client.StoreNotFound("artifact not found"),
        {"kind": "tool_result"},
        {"kind": "reviewer_verdict_disagreement"},
    ]
    monkeypatch.setattr(reviewer_agent, "create_reviewer_agent", lambda **kwargs: harness.agent)
    monkeypatch.setattr(sys, "argv", ["reviewer", "backfill-review-holds", "--artifact-ids-file", str(target)])

    with pytest.raises(SystemExit) as error:
        reviewer_agent.main()
    assert error.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["held"] == 2
    assert [(f["artifact_id"], f["error_category"]) for f in report["failures"]] == [
        ("art_missing", "store_not_found"), ("art_other", "store_invalid"),
    ]
    assert store.artifact_hold.await_args_list == [
        call("art_review", holder="reviewer-primary:review-history", reason="review-history"),
        call("art_disagreement", holder="reviewer-primary:verdict-disagreement", reason="verdict-disagreement"),
    ]
