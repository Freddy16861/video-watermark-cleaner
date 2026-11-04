"""Software licensing for the commercial edition (Fredicense).

The personal edition (running from source, no `edition.json`) never reaches this code
beyond `require_access()` / `status()` returning at once: no checks, no network.

The commercial edition follows the Fredicense SDK (D:/Fredicense/packages/sdk): the
service signs a credential (compact JWS, Ed25519) bound to this product, this device
and a version range; it is verified against the pinned public key on every check and
stored with a clock high-water mark, so it keeps working offline until its offline
limit and a rolled-back clock is refused. A trial is claimed online on first start.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import __version__, paths
from .i18n import tr

LOGGER = logging.getLogger(__name__)

PRODUCT_ID = "fremover"
ENDPOINT = "https://fredicense-api.freclcly.cn"
PUBLIC_KEYS: Dict[str, Dict[str, str]] = {
    "production-v1": {"kty": "OKP", "crv": "Ed25519", "x": "9mkpRjDGtMcj8MOMVJtTt_dOXxRreaFu5vNfG-_bE54"},
}
DAY_MS = 86_400_000
REFRESH_MS = 6 * 60 * 60 * 1000
CLOCK_SLACK_MS = 60_000
TIMEOUT_S = 8

# Server refusals that, for the current credential, stay in force while offline.
_STICKY = {"REVOKED", "DISABLED", "DEVICE_UNBOUND", "EXPIRED", "TRIAL_DISABLED",
           "PRODUCT_UNAVAILABLE", "VERSION_NOT_ALLOWED"}

_MESSAGES = {
    "NETWORK_ERROR": "无法连接授权服务，请检查网络后重试",
    "INVALID_RESPONSE": "授权服务响应异常，请稍后重试",
    "INVALID_SIGNATURE": "授权凭证签名或格式无效",
    "WRONG_PRODUCT": "凭证不属于此产品",
    "WRONG_DEVICE": "凭证不属于此设备",
    "VERSION_NOT_ALLOWED": "当前软件版本不在授权范围内",
    "CLOCK_ROLLBACK": "检测到系统时间回退，请恢复正确时间后重试",
    "EXPIRED": "授权已到期，请续期或激活新授权",
    "OFFLINE_EXPIRED": "离线宽限已结束，请联网验证",
    "NOT_INITIALIZED": "请联网领取试用或激活授权",
    "STORAGE_CORRUPT": "本地授权数据损坏，请重新激活",
    "STORAGE_ERROR": "本地授权存储失败，请检查权限",
    "LICENSE_NOT_FOUND": "授权码无效，请检查后重试",
    "DEVICE_LIMIT": "这个授权码已达到设备数量上限",
    "DEVICE_UNBOUND": "这台电脑已被解除授权，请重新激活",
    "DISABLED": "授权已被停用",
    "REVOKED": "授权已被撤销",
    "TRIAL_DISABLED": "试用已关闭，请激活授权",
    "PRODUCT_UNAVAILABLE": "产品暂不可用",
    "RATE_LIMITED": "请求过于频繁，请稍后重试",
    "INVALID_INPUT": "授权码格式不正确",
    "DENIED": "服务器已确认当前授权不可用，请联网处理或激活新授权",
}


class LicenseError(Exception):
    def __init__(self, code: str, status: int = 400, message: Optional[str] = None) -> None:
        self.code = code
        self.status = status
        super().__init__(message or tr(_MESSAGES.get(code, "授权请求失败")))


def is_commercial() -> bool:
    return paths.edition() == "commercial"


# -- credential -------------------------------------------------------------------------

@dataclass(frozen=True)
class Credential:
    kind: str                       # trial | license
    id: str
    product_id: str
    device_hash: str
    version_range: str
    issued_at: int
    expires_at: Optional[int]
    offline_until: Optional[int]


_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_PRODUCT = re.compile(r"^[a-z][a-z0-9-]{1,63}$")
_DEVICE = re.compile(r"^[a-f0-9]{64}$")
_FIELDS = {"v", "kind", "id", "activationId", "productId", "deviceHash", "versionRange",
           "issuedAt", "expiresAt", "offlineUntil"}


def _b64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _int(value: Any, nullable: bool = False) -> bool:
    if value is None:
        return nullable
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def verify_credential(token: str, keys: Dict[str, Dict[str, str]]) -> Credential:
    """Check the signature with a pinned key and the payload's shape (as the TypeScript
    core does: EdDSA only, `typ` fredicense-v1, strict fields)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from nodesemver import valid_range

    try:
        head, body, sig = token.split(".")
        header = json.loads(_b64(head))
        kid = header.get("kid")
        if header.get("alg") != "EdDSA" or header.get("typ") != "fredicense-v1" or kid not in keys:
            raise ValueError("header")
        jwk = keys[kid]
        if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
            raise ValueError("key")
        Ed25519PublicKey.from_public_bytes(_b64(jwk["x"])).verify(_b64(sig), f"{head}.{body}".encode("ascii"))
        p = json.loads(_b64(body))
        if (not isinstance(p, dict) or set(p) - _FIELDS or p.get("v") != 1
                or p.get("kind") not in ("trial", "license")
                or not isinstance(p.get("id"), str) or not _UUID.match(p["id"])
                or ("activationId" in p and not (isinstance(p["activationId"], str) and _UUID.match(p["activationId"])))
                or not isinstance(p.get("productId"), str) or not _PRODUCT.match(p["productId"])
                or not isinstance(p.get("deviceHash"), str) or not _DEVICE.match(p["deviceHash"])
                or not isinstance(p.get("versionRange"), str) or len(p["versionRange"]) > 200
                or valid_range(p["versionRange"], False) is None
                or not _int(p.get("issuedAt")) or "expiresAt" not in p or not _int(p["expiresAt"], True)
                or "offlineUntil" not in p or not _int(p["offlineUntil"], True)):
            raise ValueError("payload")
    except Exception as exc:
        raise LicenseError("INVALID_SIGNATURE") from exc
    return Credential(p["kind"], p["id"], p["productId"], p["deviceHash"], p["versionRange"],
                      p["issuedAt"], p["expiresAt"], p["offlineUntil"])


def check_binding(c: Credential, product_id: str, device_hash: str, version: str) -> None:
    from nodesemver import satisfies

    if c.product_id != product_id:
        raise LicenseError("WRONG_PRODUCT")
    if c.device_hash != device_hash:
        raise LicenseError("WRONG_DEVICE")
    if not satisfies(version, c.version_range, loose=False):
        raise LicenseError("VERSION_NOT_ALLOWED")


def check_time(c: Credential, now: int) -> None:
    if now + CLOCK_SLACK_MS < c.issued_at:
        raise LicenseError("CLOCK_ROLLBACK")
    if c.expires_at is not None and now >= c.expires_at:
        raise LicenseError("EXPIRED")
    if c.offline_until is not None and now >= c.offline_until:
        raise LicenseError("OFFLINE_EXPIRED")


# -- device and storage -----------------------------------------------------------------

def device_fingerprint(product_id: str, machine_id: str) -> str:
    """Same hash as the SDK's deviceFingerprint(): only this leaves the machine."""
    return hashlib.sha256(f"fredicense:v1:{product_id}:{machine_id}".encode()).hexdigest()


def machine_id() -> str:
    """Windows MachineGuid (64-bit registry view), lower case."""
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                        winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
        return str(winreg.QueryValueEx(key, "MachineGuid")[0]).lower()


class FileStorage:
    """The saved state as one file, encrypted for the current Windows user (DPAPI) and
    replaced atomically."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> Optional[dict]:
        if not self.path.exists():
            return None
        try:
            import win32crypt

            raw = win32crypt.CryptUnprotectData(self.path.read_bytes(), None, None, None, 0)[1]
            state = json.loads(raw)
            if (not isinstance(state, dict) or not _int(state.get("highWater")) or not _int(state.get("lastOnline"))
                    or not isinstance(state.get("token", ""), str) or not isinstance(state.get("denied", ""), str)):
                raise ValueError("shape")
            return state
        except Exception as exc:
            raise LicenseError("STORAGE_CORRUPT") from exc

    def save(self, state: dict) -> None:
        import win32crypt

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            blob = win32crypt.CryptProtectData(json.dumps(state).encode(), "Fremover license", None, None, None, 0)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, self.path)
        except Exception as exc:
            raise LicenseError("STORAGE_ERROR") from exc


# -- client -----------------------------------------------------------------------------

Transport = Callable[[str, dict], "tuple[int, Any]"]   # (url, body) -> (HTTP status, parsed JSON)


def _http_post(url: str, body: dict) -> "tuple[int, Any]":
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": f"Fremover/{__version__}"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except Exception as exc:
        raise LicenseError("NETWORK_ERROR", 503) from exc
    try:
        return status, json.loads(raw)
    except Exception as exc:
        raise LicenseError("INVALID_RESPONSE", 503) from exc


class LicenseClient:
    """Python port of the Fredicense SDK's LicenseClient (same requests, checks and
    saved state). Thread-safe."""

    def __init__(self, endpoint: str, product_id: str, device_hash: str, version: str,
                 keys: Dict[str, Dict[str, str]], storage, clock: Callable[[], int] = lambda: int(time.time() * 1000),
                 transport: Transport = _http_post, refresh_ms: int = REFRESH_MS) -> None:
        if not (endpoint.startswith("https://") or re.match(r"^http://(127\.0\.0\.1|localhost)(:\d+)?(/|$)", endpoint)):
            raise ValueError("授权服务需要 HTTPS")
        self.endpoint = endpoint.rstrip("/")
        self.product_id, self.device_hash, self.version = product_id, device_hash, version
        self.keys, self.storage, self.clock, self.transport = keys, storage, clock, transport
        self.refresh_ms = min(refresh_ms, DAY_MS // 2)
        self.saved: dict = {"highWater": 0, "lastOnline": 0}
        self.initialized = False
        self.lock = threading.RLock()

    def _persist(self) -> None:
        self.storage.save(dict(self.saved))

    def _receive(self, path: str, extra: dict) -> Credential:
        status, data = self.transport(self.endpoint + path, {"productId": self.product_id, "deviceHash": self.device_hash,
                                                            "version": self.version, **extra})
        if not isinstance(data, dict):
            raise LicenseError("INVALID_RESPONSE", 503)
        if status >= 400:
            error = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = error.get("code") if isinstance(error.get("code"), str) else "SERVER_ERROR"
            # only a refusal of the current credential is remembered; a rejected new code keeps access
            if path != "/v1/licenses/activate" and code in _STICKY and self.saved.get("token"):
                self.saved["denied"] = code
                self._persist()
            raise LicenseError(code, status)
        if not isinstance(data.get("credential"), str):
            raise LicenseError("INVALID_RESPONSE", 503)
        c = verify_credential(data["credential"], self.keys)
        check_binding(c, self.product_id, self.device_hash, self.version)
        server_time = data.get("serverTime")
        if not isinstance(server_time, (int, float)) or isinstance(server_time, bool) or abs(server_time - c.issued_at) > CLOCK_SLACK_MS:
            raise LicenseError("INVALID_RESPONSE", 503)
        now = self.clock()
        self.saved = {"token": data["credential"], "highWater": max(self.saved.get("highWater", 0), now, c.issued_at),
                      "lastOnline": now}
        self._persist()
        return c

    def initialize(self, start_trial: bool = True, online: bool = True) -> dict:
        """Load the saved state; without a credential, claim the trial (needs the network)."""
        with self.lock:
            if not self.initialized:
                try:
                    self.saved = self.storage.load() or {"highWater": 0, "lastOnline": 0}
                except LicenseError as exc:
                    return _failure(exc)
                self.initialized = True
                if not self.saved.get("token") and start_trial:
                    try:
                        self._receive("/v1/trials/start", {})
                    except LicenseError as exc:
                        return _failure(exc)   # the real reason, not "not initialized"
            return self._evaluate(online)

    def status(self, online: bool = True) -> dict:
        with self.lock:
            if not self.initialized:
                return self.initialize(online=online)
            return self._evaluate(online)

    def activate(self, code: str) -> dict:
        with self.lock:
            if not self.initialized:
                self.initialize(start_trial=False, online=False)
            try:
                self._receive("/v1/licenses/activate", {"code": code.strip().upper()})
            except LicenseError as exc:
                return _failure(exc)
            return self._evaluate(online=False)

    def refresh(self) -> dict:
        with self.lock:
            if not self.initialized:
                self.initialize(start_trial=False, online=False)
            if not self.saved.get("token"):
                try:
                    self._receive("/v1/trials/start", {})
                except LicenseError as exc:
                    return _failure(exc)
            self.saved["lastOnline"] = 0
            return self._evaluate(online=True)

    def _evaluate(self, online: bool) -> dict:
        try:
            token = self.saved.get("token")
            if not token:
                raise LicenseError("NOT_INITIALIZED")
            local_now = self.clock()
            if local_now + CLOCK_SLACK_MS < self.saved.get("highWater", 0):
                raise LicenseError("CLOCK_ROLLBACK")
            c = verify_credential(token, self.keys)
            check_binding(c, self.product_id, self.device_hash, self.version)
            offline = False
            if online and (local_now - self.saved.get("lastOnline", 0) >= self.refresh_ms or self.saved.get("denied")):
                try:
                    c = self._receive("/v1/trials/refresh" if c.kind == "trial" else "/v1/licenses/validate",
                                      {} if c.kind == "trial" else {"credential": token})
                except LicenseError as exc:
                    if exc.code in ("NETWORK_ERROR", "RATE_LIMITED") or exc.status >= 500:
                        offline = True
                    else:
                        raise
            if self.saved.get("denied"):
                raise LicenseError(self.saved["denied"], message=tr(_MESSAGES["DENIED"]))
            now = max(local_now, self.saved.get("highWater", 0), c.issued_at)
            check_time(c, now)
            self.saved["highWater"] = now
            self._persist()
            state = "TRIAL" if c.kind == "trial" else ("PERMANENT" if c.expires_at is None else "ACTIVE")
            # "offline" only when a check with the service failed (the UI says so); a check that
            # was simply not due is not offline
            return {"allowed": True, "state": state, "offline": offline,
                    "remaining_ms": None if c.expires_at is None else c.expires_at - now,
                    "expires_at": c.expires_at, "message": ""}
        except LicenseError as exc:
            return _failure(exc)


def _failure(exc: LicenseError) -> dict:
    return {"allowed": False, "state": exc.code, "message": str(exc), "remaining_ms": None, "expires_at": None,
            "offline": False}


# -- the app's license --------------------------------------------------------------------

_CLIENT: Optional[LicenseClient] = None
_CLIENT_LOCK = threading.Lock()


def client() -> LicenseClient:
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            _CLIENT = LicenseClient(ENDPOINT, PRODUCT_ID, device_fingerprint(PRODUCT_ID, machine_id()), __version__,
                                    PUBLIC_KEYS, FileStorage(paths.LICENSE_FILE))
        return _CLIENT


def status(online: bool = True) -> dict:
    """The license as the UI shows it; {"edition": "personal"} when there is none to check."""
    if not is_commercial():
        return {"edition": "personal", "allowed": True}
    return {"edition": "commercial", **client().status(online)}


def require_access() -> None:
    """Call where real work starts. Raises LicenseError when the commercial edition is not
    licensed; returns at once in the personal edition."""
    if not is_commercial():
        return
    result = client().status(online=True)
    if not result["allowed"]:
        raise LicenseError(result["state"], 403, result["message"])
