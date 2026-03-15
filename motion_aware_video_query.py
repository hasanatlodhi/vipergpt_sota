"""
Motion-Aware Video Reasoning Pipeline
======================================
Uses open-vocabulary detection (GroundingDINO) + dense optical flow (RAFT)
for query-driven object tracking, then sends collected evidence to an LLM
for final answer generation.

Pipeline:
  1. Parse the natural-language query to extract the target object phrase.
  2. Run GroundingDINO on the first frame to get initial bounding boxes.
  3. For each consecutive frame pair, compute dense optical flow via RAFT.
  4. Propagate bounding boxes forward using the average flow inside each box.
  5. Re-detect with GroundingDINO every N frames to correct drift.
  6. Collect per-frame tracking evidence (box positions, motion vectors, etc.).
  7. Send the collected evidence + original query to the LLM for a final answer.

Usage:
  python motion_aware_video_query.py <video_path> <query>
  python motion_aware_video_query.py video.mp4 "How many red cars pass through the intersection?"
"""

import math
import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import decord
from decord import cpu
from PIL import Image as PILImage
from typing import List, Dict, Optional, Tuple

from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────
# OpenAI client (reuse existing api.key from the project)
# ─────────────────────────────────────────────────────────────────────
_api_key_path = os.path.join(os.path.dirname(__file__), "api.key")
with open(_api_key_path) as _f:
    _api_key = _f.read().strip()
_client = OpenAI(api_key=_api_key)


# =====================================================================
# 1. GroundingDINO — open-vocabulary object detection
# =====================================================================
class OpenVocabDetector:
    """Thin wrapper around GroundingDINO for open-vocabulary detection."""

    def __init__(self, device: str = "cuda:0",
                 box_threshold: float = 0.35,
                 text_threshold: float = 0.25):
        from groundingdino.util.inference import load_model as load_dino_model

        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

        self.model = load_dino_model(
            "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "groundingdino_swint_ogc.pth",
        )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def detect(self, image_tensor: torch.Tensor, text_query: str,
               box_threshold: float = None) -> List[Dict]:
        """
        Detect objects matching *text_query* in an image tensor [C, H, W] in [0,1].

        Returns a list of dicts:
          { 'box': [x1, y1, x2, y2],  # pixel coords, origin top-left
            'confidence': float,
            'phrase': str }
        """
        from groundingdino.util.inference import predict

        box_thr = box_threshold or self.box_threshold

        # GroundingDINO expects a normalised [C, H, W] tensor
        img = self._cap_size(image_tensor, max_side=800)
        caption = text_query if not text_query.endswith(".") else text_query
        caption = caption.strip()

        boxes, logits, phrases = predict(
            model=self.model,
            image=img,
            caption=caption,
            box_threshold=box_thr,
            text_threshold=self.text_threshold,
            device=self.device,
        )

        if boxes.shape[0] == 0:
            return []

        h, w = img.shape[-2], img.shape[-1]
        # boxes from predict() are normalised [cx, cy, w, h]
        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h

        # Scale boxes back to original resolution
        _, orig_h, orig_w = image_tensor.shape
        sx = orig_w / w
        sy = orig_h / h

        detections = []
        for i in range(boxes.shape[0]):
            detections.append({
                "box": [
                    float(x1[i] * sx),
                    float(y1[i] * sy),
                    float(x2[i] * sx),
                    float(y2[i] * sy),
                ],
                "confidence": float(logits[i]),
                "phrase": phrases[i],
            })
        return detections

    @staticmethod
    def _cap_size(image: torch.Tensor, max_side: int = 800) -> torch.Tensor:
        _, h, w = image.shape
        if max(h, w) <= max_side:
            return image
        scale = max_side / max(h, w)
        return F.interpolate(
            image.unsqueeze(0), scale_factor=scale,
            mode="bilinear", align_corners=False,
        ).squeeze(0)


# =====================================================================
# 2. RAFT optical-flow wrapper
# =====================================================================
class OpticalFlowEstimator:
    """
    Dense optical flow via RAFT (torchvision built-in).
    Falls back to Farneback (OpenCV) if torchvision RAFT is unavailable.
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self._raft_model = None
        self._use_raft = True
        try:
            from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
            weights = Raft_Large_Weights.DEFAULT
            self._raft_model = raft_large(weights=weights).to(device).eval()
            self._transforms = weights.transforms()
        except Exception:
            print("[OpticalFlowEstimator] torchvision RAFT unavailable, "
                  "falling back to OpenCV Farneback.")
            self._use_raft = False

    @torch.no_grad()
    def __call__(self, frame1: torch.Tensor, frame2: torch.Tensor) -> np.ndarray:
        """
        Compute dense optical flow from *frame1* to *frame2*.

        Parameters
        ----------
        frame1, frame2 : torch.Tensor  [C, H, W]  float in [0, 1]

        Returns
        -------
        flow : np.ndarray  [H, W, 2]  (dx, dy) in pixels
        """
        if self._use_raft:
            return self._raft_flow(frame1, frame2)
        return self._farneback_flow(frame1, frame2)

    def _raft_flow(self, f1: torch.Tensor, f2: torch.Tensor) -> np.ndarray:
        # RAFT expects [B, C, H, W] uint8-range tensors
        f1_255 = (f1 * 255).byte()
        f2_255 = (f2 * 255).byte()
        f1_t, f2_t = self._transforms(f1_255, f2_255)
        f1_t = f1_t.unsqueeze(0).to(self.device)
        f2_t = f2_t.unsqueeze(0).to(self.device)
        flow_list = self._raft_model(f1_t, f2_t)
        # last element is the finest resolution
        flow = flow_list[-1].squeeze(0).permute(1, 2, 0).cpu().numpy()  # [H, W, 2]
        return flow

    @staticmethod
    def _farneback_flow(f1: torch.Tensor, f2: torch.Tensor) -> np.ndarray:
        import cv2
        g1 = cv2.cvtColor(
            (f1.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
            cv2.COLOR_RGB2GRAY,
        )
        g2 = cv2.cvtColor(
            (f2.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
            cv2.COLOR_RGB2GRAY,
        )
        flow = cv2.calcOpticalFlowFarneback(
            g1, g2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        return flow  # [H, W, 2]


# =====================================================================
# 3. Flow-based bounding-box propagation
# =====================================================================
def propagate_box_with_flow(
    box: List[float],
    flow: np.ndarray,
    img_w: int,
    img_h: int,
) -> List[float]:
    """
    Propagate a bounding box [x1, y1, x2, y2] to the next frame using
    the average optical-flow vector inside the box.

    Parameters
    ----------
    box   : [x1, y1, x2, y2]  pixel coords
    flow  : [H, W, 2]  dense flow
    img_w, img_h : image dimensions

    Returns
    -------
    new_box : [x1, y1, x2, y2]  propagated box, clamped to image bounds
    """
    x1, y1, x2, y2 = [int(round(c)) for c in box]
    # clamp to image bounds
    x1 = max(0, min(x1, img_w - 1))
    x2 = max(0, min(x2, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    y2 = max(0, min(y2, img_h - 1))

    if x2 <= x1 or y2 <= y1:
        return box  # degenerate box

    roi_flow = flow[y1:y2, x1:x2]  # [h, w, 2]
    avg_dx = float(np.mean(roi_flow[:, :, 0]))
    avg_dy = float(np.mean(roi_flow[:, :, 1]))

    new_box = [
        max(0.0, min(box[0] + avg_dx, img_w - 1)),
        max(0.0, min(box[1] + avg_dy, img_h - 1)),
        max(0.0, min(box[2] + avg_dx, img_w - 1)),
        max(0.0, min(box[3] + avg_dy, img_h - 1)),
    ]
    return new_box


def compute_motion_magnitude(flow: np.ndarray, box: List[float]) -> float:
    """Average motion magnitude (px/frame) inside a bounding box."""
    x1, y1, x2, y2 = [int(round(c)) for c in box]
    h, w = flow.shape[:2]
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = flow[y1:y2, x1:x2]
    mag = np.sqrt(roi[:, :, 0] ** 2 + roi[:, :, 1] ** 2)
    return float(np.mean(mag))


# =====================================================================
# 4. Frame extraction (from existing codebase pattern)
# =====================================================================
def extract_frames(
    video_path: str,
    fps: float = 2.0,
    max_frames: int = 60,
) -> Tuple[torch.Tensor, List[float], float]:
    """
    Extract frames from video at target *fps*.

    Returns
    -------
    frames     : [N, C, H, W]  float in [0, 1]
    timestamps : list of floats (seconds)
    video_fps  : original video FPS
    """
    decord.bridge.set_bridge("torch")
    vr = decord.VideoReader(video_path, ctx=cpu(0))
    video_len = len(vr)
    video_fps = vr.get_avg_fps()
    duration = video_len / video_fps

    num_frames = min(max_frames, max(1, int(duration * fps)))
    idxs = np.linspace(0, video_len - 1, num_frames, dtype=int)

    frames = vr.get_batch(idxs)               # [N, H, W, C]
    frames = frames.permute(0, 3, 1, 2)       # [N, C, H, W]
    frames = frames.float() / 255.0
    timestamps = [idx / video_fps for idx in idxs]
    return frames, timestamps, video_fps


# =====================================================================
# 5. Main pipeline
# =====================================================================
def motion_aware_query(
    video_path: str,
    query: str,
    target_phrase: Optional[str] = None,
    fps: float = 2.0,
    max_frames: int = 60,
    redetect_interval: int = 5,
    device: str = "cuda:0",
    box_threshold: float = 0.30,
    verbose: bool = True,
) -> Dict:
    """
    Motion-aware video reasoning pipeline.

    Parameters
    ----------
    video_path       : path to video file
    query            : natural-language question about the video
    target_phrase    : object phrase to detect (auto-extracted from query if None)
    fps              : sampling rate
    max_frames       : cap on extracted frames
    redetect_interval: re-run GroundingDINO every N frames to correct drift
    device           : CUDA device
    box_threshold    : GroundingDINO box confidence threshold
    verbose          : print progress

    Returns
    -------
    dict with keys: answer, per_frame_evidence, track_summary
    """

    # ── 0. Resolve target phrase ──────────────────────────────────
    if target_phrase is None:
        target_phrase = _extract_target_phrase(query)
    if verbose:
        print(f"[Pipeline] Target phrase: '{target_phrase}'")
        print(f"[Pipeline] Query: '{query}'")

    # ── 1. Extract frames ─────────────────────────────────────────
    frames, timestamps, video_fps = extract_frames(video_path, fps, max_frames)
    N, C, H, W = frames.shape
    if verbose:
        print(f"[Pipeline] Extracted {N} frames ({W}x{H}) from {video_path}")

    # ── 2. Initialise models ──────────────────────────────────────
    detector = OpenVocabDetector(device=device, box_threshold=box_threshold)
    flow_est = OpticalFlowEstimator(device=device)

    # ── 3. Detect on the first frame ──────────────────────────────
    first_dets = detector.detect(frames[0], target_phrase)
    if verbose:
        print(f"[Frame 0] GroundingDINO found {len(first_dets)} object(s)")

    # Initialise tracks: each track = list of per-frame records
    tracks: Dict[int, List[Dict]] = {}
    # current_boxes: track_id -> current [x1,y1,x2,y2]
    current_boxes: Dict[int, List[float]] = {}
    next_track_id = 0

    for det in first_dets:
        tid = next_track_id
        next_track_id += 1
        current_boxes[tid] = det["box"]
        tracks[tid] = [{
            "frame_idx": 0,
            "timestamp": timestamps[0],
            "box": det["box"],
            "confidence": det["confidence"],
            "phrase": det["phrase"],
            "motion_magnitude": 0.0,
            "source": "detection",
        }]

    # ── 4. Propagate + re-detect loop ─────────────────────────────
    for fi in range(1, N):
        frame_prev = frames[fi - 1]
        frame_curr = frames[fi]

        # 4a. Compute optical flow  prev → curr
        flow = flow_est(frame_prev, frame_curr)  # [H, W, 2]

        # 4b. Propagate each box using flow
        propagated_boxes: Dict[int, List[float]] = {}
        motion_mags: Dict[int, float] = {}
        for tid, box in current_boxes.items():
            new_box = propagate_box_with_flow(box, flow, W, H)
            motion_mag = compute_motion_magnitude(flow, box)
            propagated_boxes[tid] = new_box
            motion_mags[tid] = motion_mag

        # 4c. Periodic re-detection to correct drift / pick up new objects
        if fi % redetect_interval == 0:
            new_dets = detector.detect(frame_curr, target_phrase)
            if verbose:
                print(f"[Frame {fi}] Re-detection: {len(new_dets)} object(s)")

            # Match new detections to existing tracks by IoU
            matched_tids = set()
            for det in new_dets:
                best_tid = None
                best_iou = 0.3  # minimum IoU to match
                for tid, pbox in propagated_boxes.items():
                    iou = _iou(det["box"], pbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = tid
                if best_tid is not None:
                    # Update the propagated box with the fresh detection
                    propagated_boxes[best_tid] = det["box"]
                    matched_tids.add(best_tid)
                else:
                    # New object appeared — create a new track
                    tid = next_track_id
                    next_track_id += 1
                    propagated_boxes[tid] = det["box"]
                    motion_mags[tid] = 0.0
                    tracks[tid] = []
                    if verbose:
                        print(f"  New track {tid} ('{det['phrase']}')")

        # 4d. Record per-frame state for every active track
        current_boxes = propagated_boxes
        for tid, box in current_boxes.items():
            source = "detection" if (fi % redetect_interval == 0) else "flow"
            conf = 0.0
            phrase = target_phrase
            # if we just re-detected, try to find the matching detection's confidence
            if fi % redetect_interval == 0:
                for det in new_dets:
                    if _iou(det["box"], box) > 0.5:
                        conf = det["confidence"]
                        phrase = det["phrase"]
                        break
            tracks.setdefault(tid, []).append({
                "frame_idx": fi,
                "timestamp": timestamps[fi],
                "box": box,
                "confidence": conf,
                "phrase": phrase,
                "motion_magnitude": motion_mags.get(tid, 0.0),
                "source": source,
            })

        if verbose and fi % 10 == 0:
            print(f"[Frame {fi}/{N-1}] Tracking {len(current_boxes)} object(s)")

    # ── 5. Build per-track summaries ──────────────────────────────
    track_summaries = _build_track_summaries(tracks, W, H, video_fps)
    if verbose:
        print(f"\n[Pipeline] {len(tracks)} track(s) total")
        for ts in track_summaries:
            print(f"  Track {ts['track_id']}: {ts['status']} | "
                  f"frames {ts['start_frame']}-{ts['end_frame']} | "
                  f"avg_motion={ts['avg_motion_magnitude']:.1f} px/frame")

    # ── 6. Send evidence to LLM ──────────────────────────────────
    answer = _query_llm(query, track_summaries, tracks, timestamps)
    if verbose:
        print(f"\n{'='*80}")
        print(f"FINAL ANSWER: {answer}")
        print(f"{'='*80}")

    return {
        "answer": answer,
        "per_frame_evidence": tracks,
        "track_summary": track_summaries,
        "num_frames": N,
        "target_phrase": target_phrase,
    }


# =====================================================================
# Internal helpers
# =====================================================================

def _extract_target_phrase(query: str) -> str:
    """Use the LLM to extract the target object phrase from the query."""
    prompt = (
        "Extract the main object or entity that needs to be visually detected "
        "from the following video question. Return ONLY the short noun phrase "
        "(e.g., 'red car', 'person', 'dog'). Do not return a sentence.\n\n"
        f"Question: {query}\n"
        "Object phrase:"
    )
    response = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=20,
        temperature=0.0,
    )
    phrase = response.choices[0].message.content.strip().strip('"').strip("'")
    return phrase


def _iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _build_track_summaries(
    tracks: Dict[int, List[Dict]],
    img_w: int,
    img_h: int,
    video_fps: float,
) -> List[Dict]:
    """Summarise each track with motion classification."""
    diag = math.sqrt(img_w ** 2 + img_h ** 2)
    summaries = []
    for tid, records in tracks.items():
        if not records:
            continue
        motions = [r["motion_magnitude"] for r in records]
        avg_motion = sum(motions) / len(motions)
        norm_avg = avg_motion / diag if diag > 0 else 0.0
        # An object is MOVING if its average normalised motion > 1.5% of diagonal
        status = "MOVING" if norm_avg > 0.015 else "STATIC"

        first = records[0]
        last = records[-1]
        # Total spatial displacement start→end
        dx = last["box"][0] - first["box"][0]
        dy = last["box"][1] - first["box"][1]
        total_disp = math.sqrt(dx ** 2 + dy ** 2)

        summaries.append({
            "track_id": tid,
            "phrase": first.get("phrase", ""),
            "status": status,
            "start_frame": first["frame_idx"],
            "end_frame": last["frame_idx"],
            "start_time": first["timestamp"],
            "end_time": last["timestamp"],
            "num_frames": len(records),
            "avg_motion_magnitude": round(avg_motion, 2),
            "normalised_avg_motion": round(norm_avg, 4),
            "total_displacement": round(total_disp, 2),
            "avg_confidence": round(
                sum(r["confidence"] for r in records if r["confidence"] > 0) /
                max(1, sum(1 for r in records if r["confidence"] > 0)),
                3,
            ),
        })
    return summaries


def _query_llm(
    query: str,
    track_summaries: List[Dict],
    tracks: Dict[int, List[Dict]],
    timestamps: List[float],
) -> str:
    """Send the collected tracking evidence to the LLM for final reasoning."""

    evidence_lines = []
    evidence_lines.append("=== TRACKING EVIDENCE (GroundingDINO + RAFT Optical Flow) ===")
    evidence_lines.append(f"Total frames analysed: {len(timestamps)}")
    evidence_lines.append(f"Time span: {timestamps[0]:.2f}s – {timestamps[-1]:.2f}s")
    evidence_lines.append(f"Total unique objects tracked: {len(track_summaries)}")
    evidence_lines.append("")

    moving = [s for s in track_summaries if s["status"] == "MOVING"]
    static = [s for s in track_summaries if s["status"] == "STATIC"]
    evidence_lines.append(f"MOVING objects: {len(moving)}")
    for s in moving:
        evidence_lines.append(
            f"  - Track {s['track_id']} ('{s['phrase']}'): "
            f"frames {s['start_frame']}–{s['end_frame']} "
            f"({s['start_time']:.1f}s–{s['end_time']:.1f}s), "
            f"avg motion={s['avg_motion_magnitude']} px/frame, "
            f"total displacement={s['total_displacement']} px, "
            f"avg confidence={s['avg_confidence']}"
        )
    evidence_lines.append(f"STATIC objects: {len(static)}")
    for s in static:
        evidence_lines.append(
            f"  - Track {s['track_id']} ('{s['phrase']}'): "
            f"frames {s['start_frame']}–{s['end_frame']}, "
            f"avg motion={s['avg_motion_magnitude']} px/frame"
        )
    evidence_lines.append("")

    # Add a few per-frame snapshots for richer context
    evidence_lines.append("=== PER-FRAME BOX POSITIONS (sampled) ===")
    sample_interval = max(1, len(timestamps) // 8)
    for tid, records in tracks.items():
        evidence_lines.append(f"Track {tid} ('{records[0].get('phrase', '')}'):")
        for r in records[::sample_interval]:
            bx = r["box"]
            evidence_lines.append(
                f"  frame {r['frame_idx']} (t={r['timestamp']:.2f}s): "
                f"box=[{bx[0]:.0f},{bx[1]:.0f},{bx[2]:.0f},{bx[3]:.0f}] "
                f"motion={r['motion_magnitude']:.1f} source={r['source']}"
            )
    evidence_lines.append("")

    evidence_text = "\n".join(evidence_lines)

    system_msg = (
        "You are a video understanding assistant. You are given tracking evidence "
        "collected from a video using an open-vocabulary object detector "
        "(GroundingDINO) and dense optical flow (RAFT). Each object was tracked "
        "across frames, and its motion was measured.\n\n"
        "Use the evidence to answer the user's question accurately and concisely. "
        "When the question involves counting, count only unique track IDs. "
        "When the question involves motion (passing, moving, walking, etc.), "
        "only consider objects marked as MOVING. "
        "When the question involves timing, use the provided timestamps."
    )

    user_msg = f"{evidence_text}\n\nQuestion: {query}\n\nAnswer:"

    response = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=512,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


# =====================================================================
# CLI
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Motion-Aware Video Query (GroundingDINO + RAFT + LLM)",
    )
    parser.add_argument("video_path", help="Path to video file")
    parser.add_argument("query", nargs="+", help="Natural-language question")
    parser.add_argument("--target", "-t", type=str, default=None,
                        help="Override auto-extracted target object phrase")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Frame sampling rate (default: 2)")
    parser.add_argument("--max-frames", type=int, default=60,
                        help="Max frames to extract (default: 60)")
    parser.add_argument("--redetect-interval", type=int, default=5,
                        help="Re-run GroundingDINO every N frames (default: 5)")
    parser.add_argument("--box-threshold", type=float, default=0.30,
                        help="GroundingDINO box confidence threshold (default: 0.30)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="CUDA device (default: cuda:0)")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress verbose output")
    parser.add_argument("--save-json", type=str, default=None,
                        help="Save full results to a JSON file")

    args = parser.parse_args()
    query_str = " ".join(args.query)

    result = motion_aware_query(
        video_path=args.video_path,
        query=query_str,
        target_phrase=args.target,
        fps=args.fps,
        max_frames=args.max_frames,
        redetect_interval=args.redetect_interval,
        device=args.device,
        box_threshold=args.box_threshold,
        verbose=not args.quiet,
    )

    print(f"\nAnswer: {result['answer']}")

    if args.save_json:
        # Make tracks JSON-serializable (keys are ints)
        serializable = {
            "answer": result["answer"],
            "target_phrase": result["target_phrase"],
            "num_frames": result["num_frames"],
            "track_summary": result["track_summary"],
        }
        with open(args.save_json, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"Results saved to {args.save_json}")
