"""GitHub App credential tests using local signing and a fake GitHub API."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import githubkit
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from reviewer import credentials
from reviewer.agent import ReviewerAgent
from reviewer.credentials import GithubAppConfig, GithubAppCredentials, get_github_token
from reviewer.github_client import GithubAuthError, ReviewerGithubClient


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def key_path(tmp_path, signing_key):
    path = tmp_path / "test-app.pem"
    path.touch(mode=0o600)
    path.write_bytes(signing_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ))
    return path


@pytest.fixture
def fake_github(monkeypatch, signing_key):
    from githubkit.auth import app as sdk_app

    class Clock(datetime):
        current = datetime(2026, 1, 1, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

    monkeypatch.setattr(credentials, "datetime", Clock)
    monkeypatch.setattr(sdk_app, "datetime", Clock)
    api = SimpleNamespace(
        clock=Clock, requests=[], claims=[], minted=0,
        installations=[{"id": 17}], repo_installation=17, failure=None,
    )

    def respond(request):
        path = request.url.path
        api.requests.append((request.method, path))
        scheme, bearer = request.headers["Authorization"].split(" ", 1)
        assert scheme == "Bearer"
        api.claims.append(jwt.decode(
            bearer, signing_key.public_key(), algorithms=["RS256"],
            options={"verify_exp": False, "verify_iat": False},
        ))
        if api.failure:
            return httpx.Response(api.failure, json={"message": "denied"})
        if path == "/app":
            return httpx.Response(200, json={"slug": "test-reviewer"})
        if path == "/app/installations":
            return httpx.Response(200, json=api.installations)
        if path == "/repos/org/repo/installation":
            return httpx.Response(200, json={"id": api.repo_installation})
        if path == "/repos/other/repo/installation":
            return httpx.Response(200, json={"id": 18})
        assert path in {"/app/installations/17/access_tokens", "/app/installations/18/access_tokens"}
        assert request.method == "POST"
        api.minted += 1
        return httpx.Response(201, json={
            "token": f"fake-installation-{api.minted}",
            "expires_at": (Clock.current + timedelta(hours=1)).isoformat(),
        })

    github = githubkit.GitHub
    api.review_tokens = []

    def github_client(*, auth):
        if not isinstance(auth, str):
            return github(auth=auth, transport=httpx.MockTransport(respond))

        async def submit(owner, repo, number, **payload):
            api.review_tokens.append(auth)
            return SimpleNamespace(parsed_data=SimpleNamespace(id=123))

        return SimpleNamespace(rest=SimpleNamespace(
            pulls=SimpleNamespace(async_create_review=submit),
        ))

    monkeypatch.setattr(githubkit, "GitHub", github_client)
    return api


def app_credentials(key_path, *, issuer="Iv1.fake", installation=17):
    return GithubAppCredentials(GithubAppConfig.from_config({
        "client_id": issuer,
        "installation_id": installation,
        "private_key_path": str(key_path),
    }))


@pytest.mark.parametrize("issuer", ["Iv1.fake", 12345])
def test_app_jwt_claims_and_installation_token_win(monkeypatch, key_path, fake_github, issuer):
    monkeypatch.setenv("GITHUB_TOKEN", "personal-token")
    app = app_credentials(key_path, issuer=issuer)
    assert get_github_token(github_app=app, repo="org/repo") == "fake-installation-1"
    now = int(fake_github.clock.current.timestamp())
    assert fake_github.claims == [{"iss": str(issuer), "iat": now - 60, "exp": now + 540}]
    assert fake_github.requests == [("POST", "/app/installations/17/access_tokens")]
    assert get_github_token() == "personal-token"


def test_refresh_at_five_minutes_before_expiry(key_path, fake_github):
    app = app_credentials(key_path)
    assert app.token("org/repo") == "fake-installation-1"
    fake_github.clock.current += timedelta(minutes=54, seconds=59)
    assert app.token("org/repo") == "fake-installation-1"
    fake_github.clock.current += timedelta(seconds=1)
    assert app.token("org/repo") == "fake-installation-2"


def test_discover_installation_for_each_repo(key_path, fake_github):
    app = app_credentials(key_path, installation=None)
    assert app.token("org/repo") == "fake-installation-1"
    assert app.token("other/repo") == "fake-installation-2"
    assert app.token("org/repo") == "fake-installation-1"
    assert fake_github.requests == [
        ("GET", "/repos/org/repo/installation"),
        ("POST", "/app/installations/17/access_tokens"),
        ("GET", "/repos/other/repo/installation"),
        ("POST", "/app/installations/18/access_tokens"),
    ]


def test_mint_failure_rediscovers_reinstalled_app(key_path, fake_github):
    app = app_credentials(key_path, installation=None)
    assert app.token("org/repo") == "fake-installation-1"
    fake_github.clock.current += timedelta(minutes=55)
    fake_github.repo_installation = 18
    fake_github.failure = 404
    with pytest.raises(GithubAuthError, match="installation 17.*HTTP 404"):
        app.token("org/repo")

    fake_github.failure = None
    assert app.token("org/repo") == "fake-installation-2"
    assert fake_github.requests[-3:] == [
        ("POST", "/app/installations/17/access_tokens"),
        ("GET", "/repos/org/repo/installation"),
        ("POST", "/app/installations/18/access_tokens"),
    ]


@pytest.mark.asyncio
async def test_concurrent_token_calls_mint_once(key_path, fake_github):
    app = app_credentials(key_path)
    tokens = await asyncio.gather(
        asyncio.to_thread(app.token, "org/repo"),
        asyncio.to_thread(app.token, "org/repo"),
    )
    assert tokens == ["fake-installation-1", "fake-installation-1"]
    assert fake_github.requests == [("POST", "/app/installations/17/access_tokens")]


def test_discover_only_installation_without_repo(key_path, fake_github):
    app = app_credentials(key_path, installation=None)
    assert app.token(None) == "fake-installation-1"
    assert fake_github.requests == [
        ("GET", "/app/installations"), ("POST", "/app/installations/17/access_tokens")
    ]


@pytest.mark.parametrize("installations", [[], [{"id": 17}, {"id": 18}]])
def test_no_repo_requires_exactly_one_installation(key_path, fake_github, installations):
    fake_github.installations = installations
    app = app_credentials(key_path, installation=None)
    with pytest.raises(GithubAuthError, match="exactly one installation"):
        app.token(None)


@pytest.mark.parametrize("mode", [0o620, 0o602, 0o640, 0o604])
def test_key_accessible_by_group_or_others_rejected(monkeypatch, key_path, mode):
    monkeypatch.setenv("GITHUB_TOKEN", "personal-token")
    key_path.chmod(mode)
    with pytest.raises(GithubAuthError, match="must not be accessible by group or others"):
        get_github_token(github_app=app_credentials(key_path))


def test_symlink_to_publicly_readable_key_rejected(tmp_path, key_path):
    key_path.chmod(0o644)
    link = tmp_path / "app-link.pem"
    link.symlink_to(key_path)
    with pytest.raises(GithubAuthError, match="must not be accessible by group or others"):
        get_github_token(github_app=app_credentials(link))


def test_wrong_owner_rejected(monkeypatch, key_path):
    monkeypatch.setattr(credentials.os, "getuid", lambda: key_path.stat().st_uid + 1)
    with pytest.raises(GithubAuthError, match="owned by the agent user"):
        get_github_token(github_app=app_credentials(key_path))


def test_missing_key_does_not_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_TOKEN", "personal-token")
    with pytest.raises(GithubAuthError, match="key is missing or unreadable"):
        get_github_token(github_app=app_credentials(tmp_path / "missing.pem"))


@pytest.mark.asyncio
async def test_mint_error_never_posts_using_explicit_or_personal_token(
    monkeypatch, key_path, fake_github,
):
    monkeypatch.setenv("GITHUB_TOKEN", "personal-token")
    fake_github.failure = 403
    client = ReviewerGithubClient(token="explicit-token", github_app=app_credentials(key_path))
    with pytest.raises(GithubAuthError, match="mint installation token.*HTTP 403"):
        await client.submit_review("org/repo", 1, body="review", comments=[])
    assert fake_github.requests == [("POST", "/app/installations/17/access_tokens")]


@pytest.mark.asyncio
async def test_review_submission_uses_refreshed_app_token(key_path, fake_github):
    client = ReviewerGithubClient(github_app=app_credentials(key_path))
    await client.submit_review("org/repo", 1, body="review", comments=[])
    fake_github.clock.current += timedelta(minutes=55)
    await client.submit_review("org/repo", 2, body="review", comments=[])
    assert fake_github.review_tokens == ["fake-installation-1", "fake-installation-2"]


@pytest.mark.asyncio
async def test_health_reports_app_identity_without_minting(tmp_path, key_path, fake_github):
    config = tmp_path / "config.yaml"
    config.write_text(
        f"github_app:\n  client_id: Iv1.fake\n  installation_id: null\n"
        f"  private_key_path: {key_path}\n"
    )
    agent = ReviewerAgent(agent_id="reviewer-test", bus_url="http://mock", config_path=str(config))
    for _ in range(2):
        health = await agent.handle_health_check({})
        assert health["agent_id"] == "reviewer-test"
        assert health["review_identity"] == "test-reviewer[bot]"
    assert fake_github.requests == [("GET", "/app")]


@pytest.mark.asyncio
async def test_invalid_app_config_is_reported_in_health_and_blocks_review(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv("GITHUB_TOKEN", "personal-token")
    config = tmp_path / "config.yaml"
    config.write_text("github_app: {}\n")
    agent = ReviewerAgent(agent_id="reviewer-test", bus_url="http://mock", config_path=str(config))
    health = await agent.handle_health_check({})
    assert health["review_identity"] is None
    assert "github_app.client_id" in health["review_identity_error"]
    review = await agent.handle_review_pr({"repo": "org/repo", "pr_number": 1})
    assert "github_app.client_id" in review["error"]
