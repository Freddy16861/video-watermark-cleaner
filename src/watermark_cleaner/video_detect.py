"""Automatic watermark finding on videos with Florence-2, on frames sampled across the video.

The pixel-stability detector (detector.py) assumes a watermark sits in one place for the
whole video. Platform watermarks often do not: a Douyin mark sits top-left for the first
half and bottom-right for the second, and on a still shot the scene itself is as stable
as any watermark. Here every sampled frame is searched like a photo (Florence-2 proposal,
OCR confirmation, see still_detect), and the findings are grouped by position:

* a group seen on every sample is a static watermark for the whole video;
* a group seen on some samples is measured frame by frame (edge correlation with its own
  look) to find the stretches of the video where it is shown, so it is only inpainted
  there;
* single sightings of a same-sized box at a new place on consecutive samples form one
  moving watermark, handed to SAM 2.1 tracking from its first sighting.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import refine_candidate_mask
from .masking import dilate
from .still_detect import Box, Finding, _area, _mask_for, _overlap, _polygons_mask, find_in_image
from .video_io import iter_frames, probe, read_frames

LOGGER = logging.getLogger(__name__)

SAMPLES = 8
Range = Tuple[int, int]   # [start, end) frame indices


@dataclass
class VideoFinding:
    box: Box                       # where it was first seen, full-resolution pixels
    kind: str                      # still_detect kinds, or "moving"
    confirmed: bool
    frame_index: int               # the sample frame it was first seen on
    mask: Optional[np.ndarray] = None
    frames: Optional[List[Range]] = None   # where it is shown; None: the whole video

    @property
    def moving(self) -> bool:
        return self.kind == "moving"


@dataclass
class _Group:
    box: Box
    finding: Finding
    seen: List[int]                # sample numbers

    def add(self, sample: int, finding: Finding) -> None:
        """Another sighting; Florence sometimes boxes only part of a watermark, so the
        group keeps the union of its boxes."""
        self.seen.append(sample)
        a, b = self.box, finding.box
        self.box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        if finding.confirmed and not self.finding.confirmed:
            self.finding = finding


def _same_place(a: Box, b: Box) -> bool:
    return _overlap(a, b) > 0.6


def _same_size(a: Box, b: Box) -> bool:
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    return 0.8 < wa / max(wb, 1e-6) < 1.25 and 0.8 < ha / max(hb, 1e-6) < 1.25


def sample_indices(frame_count: int, samples: int = SAMPLES) -> List[int]:
    count = max(1, min(samples, frame_count))
    return sorted({min(frame_count - 1, int((k + 0.5) * frame_count / count)) for k in range(count)})


def group_sightings(sightings: Sequence[List[Finding]]) -> List[_Group]:
    """Findings of every sample, grouped by position (in order of first sighting)."""
    groups: List[_Group] = []
    for sample, findings in enumerate(sightings):
        for f in findings:
            group = next((g for g in groups if sample not in g.seen and _same_place(g.box, f.box)), None)
            if group is None:
                groups.append(_Group(f.box, f, [sample]))
            else:
                group.add(sample, f)
    return groups


def chain_moving(groups: List[_Group], min_length: int = 3, max_gap: int = 2) -> Tuple[List[List[_Group]], List[_Group]]:
    """Split single-sighting groups into chains (one box size, a new place on each of
    nearby samples, up to `max_gap` samples missed in between: a moving watermark) and
    the rest."""
    singles = sorted((g for g in groups if len(g.seen) == 1 and g.finding.kind != "tiled"), key=lambda g: g.seen[0])
    chains: List[List[_Group]] = []
    for g in singles:
        chain = next((c for c in chains if 0 < g.seen[0] - c[-1].seen[0] <= max_gap + 1
                      and _same_size(c[-1].box, g.box)), None)
        if chain is None:
            chains.append([g])
        else:
            chain.append(g)
    moving = [c for c in chains if len(c) >= min_length]
    used = {id(g) for c in moving for g in c}
    return moving, [g for g in groups if id(g) not in used]


def _edges(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-6 else 0.0


def runs(present: np.ndarray, fps: float) -> List[Range]:
    """Stretches of `present` frames: gaps under 0.5 s are closed, blips under 0.2 s
    dropped, and each stretch is widened by 0.2 s for watermarks that fade in or out."""
    n = len(present)
    gap, blip, pad = int(round(0.5 * fps)), int(round(0.2 * fps)), int(round(0.2 * fps))
    spans: List[List[int]] = []
    i = 0
    while i < n:
        if present[i]:
            j = i
            while j < n and present[j]:
                j += 1
            if spans and i - spans[-1][1] <= gap:
                spans[-1][1] = j
            else:
                spans.append([i, j])
            i = j
        else:
            i += 1
    out: List[Range] = []
    for a, b in spans:
        if b - a < blip:
            continue
        a, b = max(0, a - pad), min(n, b + pad)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def presence(video: Path, boxes: Sequence[Box], seen: Sequence[Sequence[int]], fps: float,
             cancelled: Optional[Callable[[], bool]] = None) -> List[Optional[List[Range]]]:
    """For each box, the frame ranges where the watermark it frames is shown (None: all).

    Each box's look is the median of its edge maps on the frames it was seen on (`seen`,
    frame indices); every frame is scored by the correlation of its edges with that look,
    and counts as showing the watermark at half the score the sightings themselves reach.
    """
    crops = []
    for x0, y0, x1, y1 in boxes:
        crops.append((int(max(0, x0 - 4)), int(max(0, y0 - 4)), int(x1 + 4), int(y1 + 4)))
    scale = [min(1.0, 160 / max(1, c[2] - c[0])) for c in crops]
    edges: List[List[np.ndarray]] = [[] for _ in boxes]
    for index, frame in enumerate(iter_frames(video)):
        if cancelled and cancelled():
            raise RuntimeError("cancelled")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for k, (x0, y0, x1, y1) in enumerate(crops):
            crop = gray[y0:y1, x0:x1]
            if scale[k] < 1.0:
                crop = cv2.resize(crop, None, fx=scale[k], fy=scale[k], interpolation=cv2.INTER_AREA)
            edges[k].append(_edges(crop))
    out: List[Optional[List[Range]]] = []
    for k in range(len(boxes)):
        frames = edges[k]
        look = np.median(np.stack([frames[i] for i in seen[k] if i < len(frames)]), axis=0)
        scores = np.array([_ncc(e, look) for e in frames])
        reference = float(np.median([scores[i] for i in seen[k] if i < len(scores)]))
        present = scores >= max(0.2, 0.5 * reference)
        found = runs(present, fps)
        shown = sum(b - a for a, b in found)
        LOGGER.info("水印 %s：出现在 %d/%d 帧 %s", boxes[k], shown, len(frames), found)
        out.append(None if not found or shown >= 0.97 * len(frames) else found)
    return out


def find_in_video(video: Path, samples: int = SAMPLES,
                  progress: Optional[Callable[[float], None]] = None,
                  cancelled: Optional[Callable[[], bool]] = None) -> List[VideoFinding]:
    info = probe(video)
    indices = sample_indices(info.frame_count, samples)
    frames: List[np.ndarray] = []
    sightings: List[List[Finding]] = []
    for n, index in enumerate(indices):
        if cancelled and cancelled():
            raise RuntimeError("cancelled")
        got = read_frames(video, index, 1)
        if not got:
            break
        frames.append(got[0])
        h, w = got[0].shape[:2]
        sightings.append([f for f in find_in_image(got[0], with_masks=False) if _area(f.box) <= 0.12 * w * h])
        if progress:
            progress(0.7 * (n + 1) / len(indices))

    moving, groups = chain_moving(group_sightings(sightings))
    # Unconfirmed one-off sightings are usually Florence boxing scene content.
    groups = [g for g in groups if g.finding.confirmed or len(g.seen) > 1]

    findings: List[VideoFinding] = []
    partial = [g for g in groups if len(g.seen) < len(frames)]
    ranges = presence(video, [g.box for g in partial], [[indices[s] for s in g.seen] for g in partial],
                      info.fps or 25.0, cancelled) if partial else []
    shown = {id(g): r for g, r in zip(partial, ranges)}
    for g in groups:
        first = g.seen[0]
        f = VideoFinding(g.box, g.finding.kind, g.finding.confirmed, indices[first], frames=shown.get(id(g)))
        f.mask = _finding_mask(frames[first], g.finding)
        if g.finding.kind != "tiled":
            if len(g.seen) > 1:
                f.mask = np.maximum(f.mask, _ink([frames[s] for s in g.seen], g.box))
            # Platform watermarks often twitch a few pixels for a frame or two (Douyin's glitch
            # effect); the mask is grown to cover those poses as well.
            f.mask = dilate(f.mask, max(3, min(frames[first].shape[:2]) // 120))
        findings.append(f)
    for chain in moving:
        g = chain[0]
        confirmed = 2 * sum(c.finding.confirmed for c in chain) >= len(chain)
        f = VideoFinding(g.box, "moving", confirmed, indices[g.seen[0]])
        f.mask = _finding_mask(frames[g.seen[0]], g.finding)
        findings.append(f)
    if progress:
        progress(1.0)
    # Confirmed first, then the longest-shown.
    return sorted(findings, key=lambda f: (not f.confirmed, -_shown(f, info.frame_count)))


def _finding_mask(frame: np.ndarray, finding: Finding) -> np.ndarray:
    if finding.kind == "tiled":
        return _polygons_mask(frame.shape, finding.regions, max(2, min(frame.shape[:2]) // 200))
    return _mask_for(frame, finding.box)


def _ink(frames: Sequence[np.ndarray], box: Box) -> np.ndarray:
    """The watermark's own pixels in `box`, from the median of the frames it was seen on.

    SAM segments one frame and can drop small detached marks (the colon in "ID: 123");
    the median-frame refinement of the pixel-stability detector keeps them."""
    h, w = frames[0].shape[:2]
    blob = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    blob[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 255
    median = np.median(np.stack(frames), axis=0).astype(np.uint8)
    edges = np.median(np.stack([cv2.convertScaleAbs(_edges(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))) for f in frames]),
                      axis=0).astype(np.uint8)
    ink = refine_candidate_mask(blob, median, edges)
    return np.zeros((h, w), np.uint8) if ink is None else ink


def _shown(f: VideoFinding, frame_count: int) -> int:
    return frame_count if f.frames is None else sum(b - a for a, b in f.frames)
