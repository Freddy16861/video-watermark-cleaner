"""Licensing: the personal edition is untouched; the commercial edition follows the
Fredicense SDK (trial, activation, offline use, expiry, clock rollback, tampering)."""

from __future__ import annotations

import base64
import json
import uuid

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from watermark_cleaner import licensing, paths
from watermark_cleaner.licensing import DAY_MS, LicenseClient, LicenseError

DEVICE = licensing.device_fingerprint("fremover", "test-machine")
T0 = 1_800_000_000_000


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class FakeServer:
    """Signs credentials like the Fredicense API, with a test key."""

    def __init__(self, clock):
        self.key = Ed25519PrivateKey.generate()
        x = self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.keys = {"test-v1": {"kty": "OKP", "crv": "Ed25519", "x": _b64(x)}}
        self.clock = clock
        self.codes = {"FRED-GOOD": None, "FRED-30D": 30}   # code -> days (None = permanent)
        self.license = None                                 # (expires_at) after activation
        self.refuse = None                                  # error code to answer with
        self.offline = False
        self.version_range = "*"
        self.requests = []

    def sign(self, payload, kid="test-v1", key=None):
        head = _b64(json.dumps({"alg": "EdDSA", "kid": kid, "typ": "fredicense-v1"}).encode())
        body = _b64(json.dumps(payload).encode())
        sig = (key or self.key).sign(f"{head}.{body}".encode())
        return f"{head}.{body}.{_b64(sig)}"

    def payload(self, kind, device, expires_at, offline_until):
        return {"v": 1, "kind": kind, "id": str(uuid.uuid4()), "productId": "fremover", "deviceHash": device,
                "versionRange": self.version_range, "issuedAt": self.clock.now, "expiresAt": expires_at,
                "offlineUntil": offline_until}

    def __call__(self, url, body):
        self.requests.append((url.rsplit("/v1", 1)[1], body))
        if self.offline:
            raise LicenseError("NETWORK_ERROR", 503)
        if self.refuse:
            return 403, {"error": {"code": self.refuse, "message": "no"}}
        path, now = url.rsplit("/v1", 1)[1], self.clock.now
        if path in ("/trials/start", "/trials/refresh"):
            expires = T0 + 7 * DAY_MS
            p = self.payload("trial", body["deviceHash"], expires, min(now + DAY_MS, expires))
        elif path == "/licenses/activate":
            if body["code"] not in self.codes:
                return 404, {"error": {"code": "LICENSE_NOT_FOUND", "message": "no"}}
            days = self.codes[body["code"]]
            self.license = None if days is None else now + days * DAY_MS
            p = self.payload("license", body["deviceHash"], self.license, self.license)
        else:  # /licenses/validate
            p = self.payload("license", body["deviceHash"], self.license, self.license)
        return 200, {"credential": self.sign(p), "serverTime": now}


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


class MemoryStorage:
    def __init__(self):
        self.state = None

    def load(self):
        return None if self.state is None else dict(self.state)

    def save(self, state):
        self.state = dict(state)


@pytest.fixture
def setup():
    clock = Clock()
    server = FakeServer(clock)
    storage = MemoryStorage()

    def make(version="1.3.0", device=DEVICE):
        return LicenseClient("https://license.test", "fremover", device, version, server.keys, storage,
                             clock=clock, transport=server)

    return clock, server, storage, make


# -- personal edition --------------------------------------------------------------------

def test_personal_edition_checks_nothing_and_never_connects(monkeypatch):
    monkeypatch.delenv("WMC_EDITION", raising=False)
    monkeypatch.setattr(licensing, "client", lambda: pytest.fail("the personal edition must not build a license client"))
    monkeypatch.setattr(licensing, "_http_post", lambda *a: pytest.fail("the personal edition must not connect"))
    assert paths.edition() == "personal"
    licensing.require_access()
    assert licensing.status() == {"edition": "personal", "allowed": True}


def test_personal_edition_web_app_is_not_gated(monkeypatch):
    from fastapi.testclient import TestClient

    from watermark_cleaner.web.app import app

    monkeypatch.delenv("WMC_EDITION", raising=False)
    monkeypatch.setattr(licensing, "client", lambda: pytest.fail("no license client in the personal edition"))
    web = TestClient(app)
    assert web.get("/api/status").json()["edition"] == "personal"
    assert web.get("/api/license").json()["edition"] == "personal"
    assert web.post("/api/license/activate", json={"code": "FRED-X"}).status_code == 404
    assert web.post("/api/license/refresh").status_code == 404
    # job creation goes past the license check (and fails later on the unknown session)
    response = web.post("/api/jobs", json={"session_id": "missing", "object_ids": ["x"]})
    assert response.status_code == 404 and "x-license-required" not in response.headers


def test_commercial_edition_blocks_jobs_without_a_license(monkeypatch, setup):
    from fastapi.testclient import TestClient

    from watermark_cleaner.web.app import app

    clock, server, storage, make = setup
    server.refuse = "TRIAL_DISABLED"
    monkeypatch.setenv("WMC_EDITION", "commercial")
    client = make()
    monkeypatch.setattr(licensing, "client", lambda: client)
    web = TestClient(app)
    first = web.get("/api/license").json()
    assert first["allowed"] is False and first["state"] == "TRIAL_DISABLED"
    response = web.post("/api/jobs", json={"session_id": "missing", "object_ids": ["x"]})
    assert response.status_code == 403 and response.headers["x-license-required"]
    preview = web.post("/api/sessions/missing/preview", json={"object_ids": ["x"]})
    assert preview.status_code == 403


def test_a_refused_code_keeps_showing_the_trial(monkeypatch, setup):
    from fastapi.testclient import TestClient

    from watermark_cleaner.web.app import app

    clock, server, storage, make = setup
    monkeypatch.setenv("WMC_EDITION", "commercial")
    client = make()
    monkeypatch.setattr(licensing, "client", lambda: client)
    web = TestClient(app)
    assert web.get("/api/license").json()["state"] == "TRIAL"
    refused = web.post("/api/license/activate", json={"code": "FRED-NOPE"}).json()
    assert refused["allowed"] and refused["state"] == "TRIAL" and refused["activation_error"]
    activated = web.post("/api/license/activate", json={"code": "FRED-30D"}).json()
    assert activated["state"] == "ACTIVE" and "activation_error" not in activated


# -- commercial edition: the SDK's behaviour ---------------------------------------------

def test_trial_is_claimed_on_first_start_and_counts_down(setup):
    clock, server, storage, make = setup
    status = make().status()
    assert status["allowed"] and status["state"] == "TRIAL"
    assert status["remaining_ms"] == 7 * DAY_MS
    assert [p for p, _ in server.requests] == ["/trials/start"]
    assert server.requests[0][1] == {"productId": "fremover", "deviceHash": DEVICE, "version": "1.3.0"}


def test_activation_and_a_rejected_code_keeps_access(setup):
    clock, server, storage, make = setup
    client = make()
    client.status()
    bad = client.activate("fred-nope")
    assert not bad["allowed"] and bad["state"] == "LICENSE_NOT_FOUND"
    assert client.status(online=False)["state"] == "TRIAL"        # the trial still works
    good = client.activate(" fred-30d ")
    assert good["allowed"] and good["state"] == "ACTIVE" and good["remaining_ms"] == 30 * DAY_MS
    assert make().status(online=False)["state"] == "ACTIVE"       # saved: a restart keeps it
    assert client.activate("FRED-GOOD")["state"] == "PERMANENT"


def test_offline_use_until_the_offline_limit(setup):
    clock, server, storage, make = setup
    client = make()
    client.activate("FRED-30D")
    server.offline = True
    clock.now += 10 * DAY_MS
    status = client.status()
    assert status["allowed"] and status["offline"]
    clock.now += 25 * DAY_MS
    assert client.status()["state"] == "EXPIRED"


def test_trial_offline_limit_is_one_day(setup):
    clock, server, storage, make = setup
    client = make()
    client.status()
    server.offline = True
    clock.now += DAY_MS + 1
    assert client.status()["state"] == "OFFLINE_EXPIRED"
    server.offline = False
    assert client.refresh()["state"] == "TRIAL"


def test_clock_rollback_is_refused(setup):
    clock, server, storage, make = setup
    client = make()
    client.activate("FRED-30D")
    clock.now += 5 * DAY_MS
    client.status(online=False)
    clock.now -= 2 * DAY_MS
    assert client.status(online=False)["state"] == "CLOCK_ROLLBACK"


def test_revocation_is_remembered_offline(setup):
    clock, server, storage, make = setup
    client = make()
    client.activate("FRED-GOOD")
    clock.now += 7 * 60 * 60 * 1000          # past the refresh interval
    server.refuse = "REVOKED"
    assert client.status()["state"] == "REVOKED"
    server.refuse, server.offline = None, True
    assert client.status()["state"] == "REVOKED"
    assert make().status(online=False)["state"] == "REVOKED"


@pytest.mark.parametrize("tamper", ["payload", "signature", "other_key", "unknown_kid", "extra_field"])
def test_tampered_credentials_are_rejected(setup, tamper):
    clock, server, storage, make = setup
    client = make()
    client.activate("FRED-30D")
    head, body, sig = storage.state["token"].split(".")
    payload = json.loads(base64.urlsafe_b64decode(body + "=="))
    if tamper == "payload":
        payload["expiresAt"] = None
        token = f"{head}.{_b64(json.dumps(payload).encode())}.{sig}"
    elif tamper == "signature":
        token = f"{head}.{body}.{_b64(b'x' * 64)}"
    elif tamper == "other_key":
        token = server.sign(payload, key=Ed25519PrivateKey.generate())
    elif tamper == "unknown_kid":
        token = server.sign(payload, kid="other-v1")
    else:
        token = server.sign({**payload, "admin": True})
    storage.state["token"] = token
    assert make().status(online=False)["state"] == "INVALID_SIGNATURE"


def test_credentials_are_bound_to_device_and_version(setup):
    clock, server, storage, make = setup
    make().activate("FRED-30D")
    assert make(device="0" * 64).status(online=False)["state"] == "WRONG_DEVICE"
    server.version_range = ">=2.0.0"
    assert not make().activate("FRED-30D")["allowed"]


def test_server_time_must_match_the_credential(setup):
    clock, server, storage, make = setup
    real = server.__call__

    def skewed(url, body):
        status, data = real(url, body)
        return status, {**data, "serverTime": data["serverTime"] + 5 * 60_000}

    client = LicenseClient("https://license.test", "fremover", DEVICE, "1.3.0", server.keys, storage,
                           clock=clock, transport=skewed)
    assert client.status()["state"] == "INVALID_RESPONSE"


def test_only_https_or_loopback_endpoints(setup):
    clock, server, storage, make = setup
    with pytest.raises(ValueError):
        LicenseClient("http://license.test", "fremover", DEVICE, "1.3.0", server.keys, storage)
    LicenseClient("http://127.0.0.1:8787", "fremover", DEVICE, "1.3.0", server.keys, storage)


def test_device_hash_matches_the_typescript_sdk():
    # node: sha256("fredicense:v1:fremover:4c4c4544-0042-5a10-8053-c4c04f4d4e32")
    assert licensing.device_fingerprint("fremover", "4c4c4544-0042-5a10-8053-c4c04f4d4e32") == \
        "3afcb15e2bbb479d394bfd5c95d1a62dae950a78527bc1347cb8b0a03316509c"


def test_saved_license_is_encrypted_and_corruption_is_reported(tmp_path):
    store = licensing.FileStorage(tmp_path / "license.dat")
    state = {"token": "a.b.c", "highWater": 5, "lastOnline": 3}
    store.save(state)
    assert b"a.b.c" not in (tmp_path / "license.dat").read_bytes()   # DPAPI, not plain JSON
    assert store.load() == state
    (tmp_path / "license.dat").write_bytes(b"garbage")
    with pytest.raises(LicenseError) as err:
        store.load()
    assert err.value.code == "STORAGE_CORRUPT"
