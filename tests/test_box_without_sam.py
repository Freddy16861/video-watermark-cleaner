"""Without CUDA there is no SAM 2.1: a dragged box must still work, as the plain rectangle."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from watermark_cleaner.tracking import box_mask

web = importlib.import_module("watermark_cleaner.web.app")


class FakeSession:
    def objects(self):
        return []

    def add_object(self, entry, mask):
        self.mask = mask
        return entry


@pytest.fixture
def session(monkeypatch):
    fake = FakeSession()
    monkeypatch.setattr(web, "sam_unavailable_reason", lambda: "no CUDA")
    monkeypatch.setattr(web, "_session", lambda _id: fake)
    monkeypatch.setattr(web, "load_still", lambda *_args: np.zeros((100, 200, 3), np.uint8))
    monkeypatch.setattr(web, "_object_payload", lambda entry: entry)
    return fake


def _add(monkeypatch, media, **json):
    monkeypatch.setattr(web, "session_media", lambda _s: media)
    return TestClient(web.app).post("/api/sessions/s/objects", json={"frame_index": 0, **json})


def test_box_mask_is_clipped_and_ignores_drag_direction():
    mask = box_mask((10, 10), (8, 7, 2, 3))
    assert (mask > 0).sum() == 7 * 5
    assert mask[3, 2] == 255 and mask[7, 8] == 255
    assert (box_mask((10, 10), (-5, -5, 50, 50)) > 0).all()


@pytest.mark.parametrize("media", ["image", "video"])
def test_box_becomes_the_mask_without_sam(session, monkeypatch, media):
    response = _add(monkeypatch, media, box=[10, 20, 49, 39], track=True)
    assert response.status_code == 200
    body = response.json()
    assert body["bbox"] == [10, 20, 40, 20]
    assert body["track"] is False  # following a moving watermark needs SAM


def test_click_without_sam_asks_for_a_box(session, monkeypatch):
    response = _add(monkeypatch, "image", points=[[5, 5, 1]])
    assert response.status_code == 400
