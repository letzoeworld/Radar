"""Experiment log: commit each inference / batch run's metrics as JSON to the user's GitHub repo.

Uses the user's GitHub connection through Emergent connectors (short-lived token, kept in memory only).
Config (backend/.env): GITHUB_CONNECTION_ID, GITHUB_REPO=owner/name, optional GITHUB_BRANCH.
"""

import base64
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone

import httpx

from lib.db import db

logger = logging.getLogger(__name__)
CONNECTORS_BASE = (os.environ.get("INTEGRATION_PROXY_URL") or "").strip() or "https://integrations.emergentagent.com"
GITHUB_API = "https://api.github.com"
_token: tuple[str, float] = ("", 0.0)


class GitHubLogError(Exception):
    pass


def enabled() -> bool:
    return bool(os.environ.get("GITHUB_CONNECTION_ID") and os.environ.get("GITHUB_REPO") and os.environ.get("EMERGENT_LLM_KEY"))


async def _github_token(fresh: bool = False) -> str:
    global _token
    token, expires = _token
    if token and not fresh and time.time() < expires - 60:
        return token
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(
            CONNECTORS_BASE.rstrip("/") + "/connectors/v2/access-token",
            headers={"Authorization": f"Bearer {os.environ['EMERGENT_LLM_KEY']}"},
            json={"connection_id": os.environ["GITHUB_CONNECTION_ID"]},
        )
    body = response.json()
    if response.status_code != 200:
        code = body.get("code", "provider_error")
        hint = "Reconnect GitHub in the chat" if code in {"connection_expired", "connection_not_found"} else body.get("message", "token request failed")
        raise GitHubLogError(f"{code}: {hint}")
    try:
        expiry = datetime.fromisoformat(body["expires_at"].replace("Z", "+00:00")).timestamp()
    except (KeyError, AttributeError, ValueError):
        expiry = time.time() + 300
    _token = (body["access_token"], expiry)
    return body["access_token"]


async def _put_file(path: str, content: str, message: str) -> str:
    repo = os.environ["GITHUB_REPO"]
    payload = {"message": message, "content": base64.b64encode(content.encode()).decode()}
    if os.environ.get("GITHUB_BRANCH"):
        payload["branch"] = os.environ["GITHUB_BRANCH"]
    for attempt in range(3):
        token = await _github_token(fresh=attempt > 0)
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.put(
                f"{GITHUB_API}/repos/{repo}/contents/{path}",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "radar-unet"},
                json=payload,
            )
        if response.status_code in (200, 201):
            return response.json()["commit"]["html_url"]
        if response.status_code == 409 and attempt < 2:  # concurrent commit moved the branch head; retry
            continue
        if response.status_code == 401 and attempt == 0:
            continue
        if response.status_code == 404:
            raise GitHubLogError("Repository not found or the connection lacks repo access: reconnect GitHub in the chat")
        raise GitHubLogError(f"GitHub returned {response.status_code}: {response.text[:200]}")
    raise GitHubLogError("GitHub commit failed after retries")


async def create_entry(kind: str, summary: dict, enabled_for_run: bool) -> str:
    """Insert a pending log entry and return its id. The commit happens in commit_entry (background)."""
    entry_id = str(uuid.uuid4())
    status = "pending" if enabled_for_run and enabled() else "disabled"
    record = {"id": entry_id, "kind": kind, "status": status, "repo_path": None, "commit_url": None, "error": None if status == "pending" else "GitHub logging not configured or turned off for this run", "created_at": datetime.now(timezone.utc).isoformat(), **summary}
    await db.experiment_logs.insert_one(record.copy())
    return entry_id


async def commit_entry(entry_id: str, document: dict) -> None:
    record = await db.experiment_logs.find_one({"id": entry_id})
    if not record or record["status"] != "pending":
        return
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    checkpoint = (record.get("checkpoint_filename") or "fallback").rsplit(".", 1)[0].replace(" ", "_")[:40]
    path = f"experiments/{stamp}_{record['kind']}_{checkpoint}_{entry_id[:8]}.json"
    iou = record.get("mean_iou")
    message = f"experiment: {record['kind']} {record['source_label']} · {checkpoint} · IoU {iou:.3f}" if iou is not None else f"experiment: {record['kind']} {record['source_label']} · {checkpoint}"
    try:
        commit_url = await _put_file(path, json.dumps({"experiment_id": entry_id, **document}, indent=2, default=str), message)
        await db.experiment_logs.update_one({"id": entry_id}, {"$set": {"status": "committed", "repo_path": path, "commit_url": commit_url}})
    except (GitHubLogError, httpx.HTTPError, KeyError) as exc:
        logger.warning("experiment log commit failed: %s", exc)
        await db.experiment_logs.update_one({"id": entry_id}, {"$set": {"status": "failed", "error": str(exc)[:300]}})
