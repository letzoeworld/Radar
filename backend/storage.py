import os

import requests

STORAGE_BASE = (os.environ.get("INTEGRATION_PROXY_URL") or "").strip() or "https://integrations.emergentagent.com"
STORAGE_URL = STORAGE_BASE.rstrip("/") + "/objstore/api/v1/storage"
APP_NAME = "radar-unet"


class StorageError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def storage_key() -> str:
    key = os.environ.get("EMERGENT_STORAGE_KEY")
    if not key:
        raise StorageError(503, "Managed storage is not configured")
    return key


def put_object(path: str, data: bytes, content_type: str) -> dict:
    response = requests.put(
        f"{STORAGE_URL}/objects/{path}",
        headers={"X-Storage-Key": storage_key(), "Content-Type": content_type},
        data=data,
        timeout=120,
    )
    if not response.ok:
        raise StorageError(response.status_code, response.text[:240] or "Storage upload failed")
    return response.json()


def get_object(path: str) -> tuple[bytes, str]:
    response = requests.get(f"{STORAGE_URL}/objects/{path}", headers={"X-Storage-Key": storage_key()}, timeout=60)
    if not response.ok:
        raise StorageError(response.status_code, response.text[:240] or "Storage read failed")
    return response.content, response.headers.get("Content-Type", "application/octet-stream")