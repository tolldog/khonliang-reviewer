"""Credential discovery for the reviewer agent.

Each credential type has one function that returns the token (or
``None``) after walking a priority chain of canonical sources. Callers
never look inside keyrings, ~/.netrc files, or vendor config files
themselves — they ask this module and trust the result.

The design principle is **delegate, don't re-implement**: each
external tool (gh, claude, etc.) already handles its own
platform-specific credential storage. We invoke the tool's CLI to
extract the current token rather than trying to crack the storage
ourselves. That keeps this module portable across generic unix
environments (Linux + macOS + BSD) without per-OS branches.

When the second consumer appears, this module promotes to a separate
``khonliang-credentials-lib`` package (see
``fr_reviewer_XXXXXXXX`` once filed). Until then, a single-module
surface inside the reviewer keeps blast radius small.

Hygiene:

- Nothing in this module logs or persists a returned token.
- All subprocess calls run with captured stdout + stderr so a leaked
  token never echoes to an inherited TTY.
- Callers should treat return values as ephemeral; never cache them.
"""

from __future__ import annotations

import logging
import os
import stat
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any
from urllib.parse import quote

from reviewer.github_client import GithubAuthError

__all__ = ["get_github_token", "get_tabbyapi_key"]


logger = logging.getLogger(__name__)


#: Env vars checked before shelling out to ``gh``. Order matches the gh
#: CLI's own precedence, so our chain does not disagree with gh about
#: which token "wins" when both are set.
_GITHUB_ENV_VARS = ("GITHUB_TOKEN", "GH_TOKEN")


@dataclass(frozen=True)
class GithubAppConfig:
    client_id: str
    installation_id: int | None
    private_key_path: str

    @classmethod
    def from_config(cls, value: Any) -> GithubAppConfig:
        if not isinstance(value, dict):
            raise GithubAuthError("github_app must be a mapping")
        client_id = value.get("client_id")
        if type(client_id) is int:
            client_id = str(client_id)
        if not isinstance(client_id, str) or not client_id.strip():
            raise GithubAuthError("github_app.client_id must be a non-empty App client ID or App ID")
        installation_id = value.get("installation_id")
        if installation_id is not None and (
            type(installation_id) is not int or installation_id <= 0
        ):
            raise GithubAuthError("github_app.installation_id must be a positive integer or null")
        key_path = value.get("private_key_path")
        if not isinstance(key_path, str) or not key_path.strip():
            raise GithubAuthError("github_app.private_key_path must be a non-empty path")
        return cls(client_id.strip(), installation_id, key_path)


class GithubAppCredentials:
    """Process-local installation tokens and App identity for one configuration."""

    def __init__(self, config: GithubAppConfig):
        self._config = config
        self._lock = Lock()
        self._installations: dict[str | None, int] = {}
        self._tokens: dict[int, tuple[str, datetime]] = {}
        self._identity: str | None = None

    def token(self, repo: str | None) -> str:
        with self._lock:
            installation_id = self._config.installation_id or self._installations.get(repo)
            if installation_id is not None:
                cached = self._tokens.get(installation_id)
                if cached is not None and datetime.now(timezone.utc) < cached[1]:
                    return cached[0]

            operation = "initialize App authentication"
            try:
                with self._app_client() as app:
                    if installation_id is None:
                        operation = f"discover installation for {repo}" if repo else "list installations"
                        if repo:
                            owner, name = repo.split("/", 1)
                            path = f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/installation"
                            installation_id = app.request("GET", path).json()["id"]
                        else:
                            installations = app.request(
                                "GET", "/app/installations", params={"per_page": 2}
                            ).json()
                            if len(installations) != 1:
                                raise GithubAuthError(
                                    "GitHub App installation discovery requires a target repository "
                                    "or exactly one installation; set github_app.installation_id"
                                )
                            installation_id = installations[0]["id"]
                    operation = f"mint installation token for installation {installation_id}"
                    try:
                        minted = app.request(
                            "POST", f"/app/installations/{installation_id}/access_tokens", json={}
                        ).json()
                        expires = datetime.fromisoformat(minted["expires_at"])
                        token = minted["token"]
                        if not isinstance(token, str) or not token or expires.tzinfo is None:
                            raise GithubAuthError("GitHub App returned an invalid installation token response")
                    except Exception:
                        # A reinstall can change the repo's installation ID.
                        if self._config.installation_id is None:
                            self._installations.pop(repo, None)
                        raise
                    self._tokens[installation_id] = (token, expires - timedelta(minutes=5))
                    if self._config.installation_id is None:
                        self._installations[repo] = installation_id
                    return token
            except GithubAuthError:
                raise
            except Exception as exc:
                raise _app_error(operation, exc) from None

    def whoami(self) -> str:
        with self._lock:
            if self._identity is None:
                try:
                    with self._app_client() as app:
                        slug = app.request("GET", "/app").json()["slug"]
                        if not isinstance(slug, str) or not slug:
                            raise GithubAuthError("GitHub App response did not contain a usable slug")
                        self._identity = f"{slug}[bot]"
                except GithubAuthError:
                    raise
                except Exception as exc:
                    raise _app_error("read App identity", exc) from None
            return self._identity

    def _app_client(self) -> Any:
        from githubkit import GitHub
        from githubkit.auth import AppAuthStrategy

        path = self._config.private_key_path
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, encoding="utf-8") as key_file:
                info = os.fstat(key_file.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise GithubAuthError(f"GitHub App key must be a regular file: {path}")
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise GithubAuthError(
                        f"GitHub App key must be owned by the agent user and "
                        f"must not be accessible by group or others: {path}"
                    )
                private_key = key_file.read()
        except (OSError, UnicodeError, ValueError):
            raise GithubAuthError(f"GitHub App key is missing or unreadable: {path}") from None

        # The SDK signs an RS256 JWT and applies it to App endpoints. We own the
        # installation token cache because the SDK's refresh margin is one minute.
        return GitHub(auth=AppAuthStrategy(
            app_id=None, client_id=self._config.client_id, private_key=private_key
        ))


def _app_error(operation: str, exc: Exception) -> GithubAuthError:
    # Do not include HTTP bodies, request headers, or signing-library input.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    detail = f"HTTP {status}" if status else type(exc).__name__
    return GithubAuthError(f"GitHub App could not {operation}: {detail}")


def get_github_token(
    *, github_app: GithubAppCredentials | None = None, repo: str | None = None
) -> str | None:
    """Return a GitHub token, or ``None`` if none can be discovered.

    Configured App authentication takes precedence and raises on failure.
    Without an App, use the following personal credential sources:

    Discovery order (each step is skipped silently if the source is
    empty / unreadable):

    1. ``GITHUB_TOKEN`` environment variable.
    2. ``GH_TOKEN`` environment variable (``gh``'s own override).
    3. ``gh auth token --hostname github.com`` subprocess — pulls the
       token from whatever keyring/keychain/credential store gh is
       configured to use on this host. Portable across unix variants
       because gh handles the platform-specific details.

    Personal tokens are never cached or logged; every call reruns discovery
    so a rotated token is picked up without restart.
    """
    if github_app is not None:
        return github_app.token(repo)
    for name in _GITHUB_ENV_VARS:
        value = os.environ.get(name)
        if value is None:
            continue
        stripped = value.strip()
        if stripped:
            return stripped
        # Whitespace-only env vars are treated as "not set" so shell
        # quoting mishaps (``export GITHUB_TOKEN=""``) don't silently
        # block the gh-CLI fallback.
    return _gh_auth_token()


def _gh_auth_token() -> str | None:
    """Ask ``gh`` for the github.com token via its own CLI.

    Returns ``None`` (with a debug-level log) whenever gh is not
    installed, the user is logged out, or the subprocess fails for any
    reason. Silence is intentional — callers decide whether to treat
    "no token" as an error.

    Runs with a **sanitized copy** of the parent env: whitespace-only
    ``GITHUB_TOKEN`` / ``GH_TOKEN`` values are stripped before gh sees
    them. Without this, gh reads the blank value as "explicitly set"
    and skips its keyring — defeating the whitespace fallback
    :func:`get_github_token` promises.
    """
    try:
        proc = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            env=_sanitized_subprocess_env(),
        )
    except FileNotFoundError:
        logger.debug("gh CLI not installed; skipping gh auth token lookup")
        return None
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.debug("gh auth token lookup failed: %s", exc)
        return None

    if proc.returncode != 0:
        # Logged out / no credentials for github.com — not an error for us,
        # the caller may be fine unauthenticated for public reads.
        logger.debug(
            "gh auth token returned %s (stderr omitted to avoid leaking state)",
            proc.returncode,
        )
        return None

    token = proc.stdout.strip()
    return token or None


#: Env var checked before reading TabbyAPI's own token file.
_TABBY_ENV_VAR = "TABBY_API_KEY"

#: Env var that overrides where TabbyAPI's ``api_tokens.yml`` lives.
_TABBY_TOKENS_FILE_ENV_VAR = "TABBY_API_TOKENS_FILE"

#: Default location of TabbyAPI's own token store on this host layout
#: (the engine's systemd WorkingDirectory). TabbyAPI generates and owns
#: this file; reading it is the same delegate-to-the-tool move as asking
#: ``gh`` for its token — the engine's store is the source of truth, so
#: key rotation on the engine side Just Works here.
_TABBY_TOKENS_FILE_DEFAULT = "/opt/tabbyapi/tabbyAPI/api_tokens.yml"


def get_tabbyapi_key() -> str | None:
    """Return the TabbyAPI ``api_key``, or ``None`` if none can be found.

    Discovery order (each step skipped silently when empty/unreadable):

    1. ``TABBY_API_KEY`` environment variable.
    2. TabbyAPI's own ``api_tokens.yml`` — path from
       ``TABBY_API_TOKENS_FILE`` when set, else the standard engine
       location. Only the ``api_key`` entry is read (never
       ``admin_key`` — the reviewer has no business with admin
       endpoints like model load/unload).

    The value is never cached or logged; every call reruns discovery so
    an engine-side key rotation is picked up without a restart.
    """
    value = os.environ.get(_TABBY_ENV_VAR)
    if value is not None and value.strip():
        return value.strip()
    path = (
        os.environ.get(_TABBY_TOKENS_FILE_ENV_VAR, "").strip()
        or _TABBY_TOKENS_FILE_DEFAULT
    )
    return _tabby_tokens_file_key(path)


def _tabby_tokens_file_key(path: str) -> str | None:
    """Read ``api_key`` from a TabbyAPI ``api_tokens.yml``.

    The file is two flat scalar keys (``api_key`` / ``admin_key``), so a
    line scan avoids a YAML dependency here and — more importantly —
    cannot be tricked into resolving anchors/includes from a file we
    don't control. Unreadable / missing / malformed files return
    ``None`` with a debug log (no token bodies, no file contents).
    """
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped.startswith("api_key:"):
                    key = stripped[len("api_key:") :].strip().strip("'\"")
                    return key or None
    except OSError as exc:
        logger.debug("tabbyapi token file unreadable at %s: %s", path, exc)
        return None
    logger.debug("tabbyapi token file at %s has no api_key entry", path)
    return None


def _sanitized_subprocess_env() -> dict[str, str]:
    """Return a copy of ``os.environ`` with whitespace-only GitHub token
    variables removed.

    Prevents gh from seeing a blank ``GITHUB_TOKEN`` / ``GH_TOKEN``
    (inherited from the parent) as "already authenticated" and
    skipping its keyring fallback. Other env vars pass through
    unchanged.
    """
    env = dict(os.environ)
    for name in _GITHUB_ENV_VARS:
        value = env.get(name)
        if value is not None and not value.strip():
            env.pop(name, None)
    return env
