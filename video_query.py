import datetime
import pathlib
import numpy as np
import pandas as pd
import torch
import decord
import json
import os
from decord import cpu
from functools import partial
from typing import List, Dict, Union, Optional

from configs import config
from vision_processes import forward, queues_in
from main_batch import run_program   # <-- this is your existing code
from image_patch import llm_query


# -----------------------------
# YOLO Tracker Integration
# -----------------------------
class VideoTracker:
    """
    Robust video object tracking using YOLO12 with ByteTrack.
    Provides persistent object tracking across frames for video understanding.
    """
    
    def __init__(self, model_path: str = 'yolo12l.pt', conf_threshold: float = 0.25):
        from ultralytics import YOLO
        
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.tracker_config = "bytetrack.yaml"
        self.class_names = self.model.names
        self._tracking_cache = {}
    
    def track_video(self, video_path: str, target_object: str = None,
                    persist: bool = True) -> Dict:
        """
        Track objects throughout a video.
        
        Parameters
        ----------
        video_path : str
            Path to the video file
        target_object : str
            Specific object class to track (optional)
        persist : bool
            Maintain track IDs across frames
            
        Returns
        -------
        dict with keys:
            - 'tracks': dict mapping track_id -> list of frame appearances
            - 'frame_detections': list of per-frame detection data
            - 'summary': tracking statistics
        """
        cache_key = f"{video_path}_{target_object}_{self.conf_threshold}"
        if cache_key in self._tracking_cache:
            return self._tracking_cache[cache_key]
        
        results = self.model.track(
            source=video_path,
            tracker=self.tracker_config,
            persist=persist,
            stream=False,
            conf=self.conf_threshold,
            verbose=False
        )
        
        tracks = {}
        frame_detections = []
        
        for frame_idx, result in enumerate(results):
            frame_data = {
                'frame_idx': frame_idx,
                'detections': []
            }
            
            if result.boxes is not None and len(result.boxes) > 0:
                height = result.orig_shape[0]
                width = result.orig_shape[1]
                
                boxes = result.boxes.xyxy.cpu()
                classes = result.boxes.cls.cpu().int().tolist()
                confidences = result.boxes.conf.cpu().tolist()
                
                track_ids = None
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().int().tolist()
                else:
                    track_ids = list(range(len(boxes)))
                
                for i in range(len(boxes)):
                    class_name = self.class_names[classes[i]]
                    
                    # Filter by target object if specified
                    if target_object is not None:
                        target_lower = target_object.lower()
                        if target_lower not in class_name.lower() and class_name.lower() not in target_lower:
                            continue
                    
                    detection = {
                        'track_id': track_ids[i],
                        'class': class_name,
                        'confidence': confidences[i],
                        'box': {
                            'x1': float(boxes[i, 0]),
                            'y1': float(boxes[i, 1]),
                            'x2': float(boxes[i, 2]),
                            'y2': float(boxes[i, 3])
                        },
                        'center': {
                            'x': float((boxes[i, 0] + boxes[i, 2]) / 2),
                            'y': float((boxes[i, 1] + boxes[i, 3]) / 2)
                        }
                    }
                    
                    frame_data['detections'].append(detection)
                    
                    # Add to tracks
                    tid = track_ids[i]
                    if tid not in tracks:
                        tracks[tid] = {
                            'class': class_name,
                            'appearances': []
                        }
                    tracks[tid]['appearances'].append({
                        'frame_idx': frame_idx,
                        'box': detection['box'],
                        'center': detection['center'],
                        'confidence': confidences[i]
                    })
            
            frame_detections.append(frame_data)
        
        # Compute summary statistics
        summary = {
            'total_frames': len(frame_detections),
            'total_tracks': len(tracks),
            'track_lengths': {tid: len(t['appearances']) for tid, t in tracks.items()},
            'objects_per_frame': [len(f['detections']) for f in frame_detections],
            'unique_classes': list(set(t['class'] for t in tracks.values()))
        }
        
        result = {
            'tracks': tracks,
            'frame_detections': frame_detections,
            'summary': summary
        }
        
        self._tracking_cache[cache_key] = result
        return result
    
    def analyze_motion(self, tracking_data: Dict, motion_threshold: float = 0.02) -> Dict:
        """
        Classify each tracked object as 'moving' or 'static' based on positional
        displacement across frames.

        Parameters
        ----------
        tracking_data : dict
            Output of track_video()
        motion_threshold : float
            Minimum *normalised* displacement (fraction of diagonal) per frame
            for an object to be considered moving.  0.02 ≈ 2 % of diagonal per
            frame – works well in practice.

        Returns
        -------
        dict  mapping  track_id -> {
            'class', 'status' ('moving'|'static'),
            'total_displacement', 'avg_displacement_per_frame',
            'first_center', 'last_center', 'num_frames'
        }
        """
        import math

        # Get video dimensions from first frame detection (if available)
        diag = None
        for fd in tracking_data.get('frame_detections', []):
            for det in fd.get('detections', []):
                box = det['box']
                w = box['x2']  # image width proxy (max x)
                h = box['y2']  # image height proxy (max y)
                diag = math.sqrt(w ** 2 + h ** 2)
                break
            if diag:
                break
        if diag is None or diag == 0:
            diag = 1.0  # fallback

        motion_info = {}
        for tid, tdata in tracking_data['tracks'].items():
            appearances = tdata['appearances']
            if len(appearances) < 2:
                motion_info[tid] = {
                    'class': tdata['class'],
                    'status': 'static',
                    'total_displacement': 0.0,
                    'avg_displacement_per_frame': 0.0,
                    'first_center': appearances[0]['center'] if appearances else None,
                    'last_center': appearances[-1]['center'] if appearances else None,
                    'num_frames': len(appearances)
                }
                continue

            total_disp = 0.0
            for i in range(1, len(appearances)):
                dx = appearances[i]['center']['x'] - appearances[i - 1]['center']['x']
                dy = appearances[i]['center']['y'] - appearances[i - 1]['center']['y']
                total_disp += math.sqrt(dx ** 2 + dy ** 2)

            avg_disp = total_disp / (len(appearances) - 1)
            norm_avg = avg_disp / diag  # normalise by diagonal

            status = 'moving' if norm_avg >= motion_threshold else 'static'

            motion_info[tid] = {
                'class': tdata['class'],
                'status': status,
                'total_displacement': round(total_disp, 2),
                'avg_displacement_per_frame': round(avg_disp, 2),
                'normalised_avg_displacement': round(norm_avg, 4),
                'first_center': appearances[0]['center'],
                'last_center': appearances[-1]['center'],
                'num_frames': len(appearances)
            }

        return motion_info

    def get_object_timeline(self, video_path: str, target_object: str) -> List[Dict]:
        """
        Get a timeline of when a specific object appears in the video.
        
        Returns list of segments where the object is visible:
        [{'start_frame': int, 'end_frame': int, 'track_id': int, 'avg_confidence': float}]
        """
        tracking_data = self.track_video(video_path, target_object)
        
        timeline = []
        for track_id, track_data in tracking_data['tracks'].items():
            if len(track_data['appearances']) > 0:
                appearances = track_data['appearances']
                frames = [a['frame_idx'] for a in appearances]
                confidences = [a['confidence'] for a in appearances]
                
                timeline.append({
                    'track_id': track_id,
                    'class': track_data['class'],
                    'start_frame': min(frames),
                    'end_frame': max(frames),
                    'total_appearances': len(frames),
                    'avg_confidence': sum(confidences) / len(confidences)
                })
        
        # Sort by start frame
        timeline.sort(key=lambda x: x['start_frame'])
        return timeline
    
    def detect_frame(self, frame: torch.Tensor, target_object: str = None) -> List[Dict]:
        """
        Detect objects in a single frame.
        
        Parameters
        ----------
        frame : torch.Tensor
            Frame tensor [C, H, W]
        target_object : str
            Specific object to detect (optional)
            
        Returns
        -------
        List of detection dicts with box, class, confidence
        """
        import numpy as np
        from PIL import Image as PILImage
        
        # Convert tensor to PIL Image
        if isinstance(frame, torch.Tensor):
            if frame.max() <= 1.0:
                frame_np = (frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            else:
                frame_np = frame.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            pil_image = PILImage.fromarray(frame_np)
        else:
            pil_image = frame
        
        results = self.model.predict(
            source=pil_image,
            conf=self.conf_threshold,
            verbose=False
        )
        
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu()
            classes = results[0].boxes.cls.cpu().int().tolist()
            confidences = results[0].boxes.conf.cpu().tolist()
            
            for i in range(len(boxes)):
                class_name = self.class_names[classes[i]]
                
                if target_object is not None:
                    target_lower = target_object.lower()
                    if target_lower not in class_name.lower() and class_name.lower() not in target_lower:
                        continue
                
                detections.append({
                    'class': class_name,
                    'confidence': confidences[i],
                    'box': {
                        'x1': float(boxes[i, 0]),
                        'y1': float(boxes[i, 1]),
                        'x2': float(boxes[i, 2]),
                        'y2': float(boxes[i, 3])
                    }
                })
        
        return detections


# ---------------------
# Motion-related query detection
# ---------------------
_MOTION_KEYWORDS = [
    'passing', 'pass', 'moving', 'move', 'walking', 'walk',
    'running', 'run', 'crossing', 'cross', 'driving', 'drive',
    'traveling', 'travel', 'going', 'go', 'coming', 'come',
    'entering', 'enter', 'leaving', 'leave', 'flying', 'fly',
    'cycling', 'cycle', 'riding', 'ride', 'approaching',
    'departing', 'turning', 'speeding', 'jogging', 'sprinting',
    'swimming', 'crawling', 'marching'
]

def _is_motion_query(query: str) -> bool:
    """Return True if the query is asking about moving/passing objects."""
    q = query.lower()
    return any(kw in q for kw in _MOTION_KEYWORDS)


# Global tracker instance (lazy initialization)
_video_tracker = None

def get_video_tracker(model_path: str = 'yolo12l.pt') -> VideoTracker:
    """Get or create the global video tracker instance."""
    global _video_tracker
    if _video_tracker is None:
        _video_tracker = VideoTracker(model_path=model_path)
    return _video_tracker


# -----------------------------
# Frame extraction
# -----------------------------
def extract_frames(
    video_path: str,
    fps: float = 2.0,
    max_frames: int = 30
):
    decord.bridge.set_bridge("torch")
    vr = decord.VideoReader(video_path, ctx=cpu(0))

    video_len = len(vr)
    video_fps = vr.get_avg_fps()
    duration = video_len / video_fps

    num_frames = min(max_frames, max(1, int(duration * fps)))
    frame_idxs = np.linspace(0, video_len - 1, num_frames, dtype=int)

    frames = vr.get_batch(frame_idxs)          # [N, H, W, C]
    frames = frames.permute(0, 3, 1, 2)        # [N, C, H, W]
    frames = frames.float() / 255.0

    timestamps = [idx / video_fps for idx in frame_idxs]
    return frames, timestamps


# -----------------------------
# Query rewriting (VERY simple)
# -----------------------------
def rewrite_query_for_frame(query: str) -> str:
    q = query.lower()

    if any(k in q for k in ["when", "moment", "time"]):
        return "Is the event described happening in this image? Answer yes or no."
    elif any(k in q for k in ["what is happening", "describe"]):
        return "Describe what is happening in this image in one sentence."
    else:
        return query


# -----------------------------
# Video-level query
# -----------------------------
def query_video(
    video_path: str,
    query: str,
    fps: float = 2.0,
    max_frames: int = 30,
    verbose: bool = True
) -> Dict:
    """
    Answer a video-level question using frame-by-frame ViperGPT inference.
    """

    # 1. Extract frames
    frames, timestamps = extract_frames(video_path, fps, max_frames)

    if verbose:
        print(f"Extracted {len(frames)} frames")

    # 2. Generate code ONCE using Codex
    model_name_codex = 'codellama' if config.codex.model == 'codellama' else 'codex'
    codex = partial(forward, model_name=model_name_codex, queues=[queues_in, None])

    with open(config.codex.prompt) as f:
        base_prompt = f.read().strip()

    code = codex(
        prompt=query,
        base_prompt=base_prompt,
        input_type="image",
        extra_context=""
    )

    if isinstance(code, list):
        code = code[0]

    if verbose:
        print("=" * 80)
        print("GENERATED CODE:")
        print(code)
        print("=" * 80)

    # 3. Run the code on each frame
    frame_results = []
    executed_code = None

    for i, frame in enumerate(frames):
        frame_query = rewrite_query_for_frame(query)

        result, full_code = run_program(
            parameters=[code, i, frame, None, frame_query],
            queues_in_=queues_in,
            input_type_="image"
        )

        # Capture the full executed code (same for every frame, just save once)
        if executed_code is None:
            executed_code = full_code

        frame_results.append({
            "frame_idx": i,
            "timestamp": timestamps[i],
            "result": result
        })

        if verbose:
            print(f"Frame {i}: {result}")

    # 4. Aggregate results with LLM
    aggregation_prompt = f"""
I analyzed a video frame by frame. Here are the results:

{chr(10).join(
    [f"Frame {r['frame_idx']} (t={r['timestamp']:.2f}s): {r['result']}"
     for r in frame_results]
)}

Original question: {query}

Using ONLY the frame results above, answer the question.
If the information is insufficient, say so clearly.
"""

    final_answer = forward(
        model_name="gpt3_general",
        prompt=aggregation_prompt,
        queues=[queues_in, None]
    )

    return {
        "answer": final_answer.strip(),
        "frame_results": frame_results,
        "num_frames": len(frames),
        "code": code,
        "executed_code": executed_code or code
    }


# -----------------------------
# Enhanced Video Query with YOLO Tracking
# -----------------------------
def query_video_with_tracking(
    video_path: str,
    query: str,
    target_objects: Optional[List[str]] = None,
    fps: float = 2.0,
    max_frames: int = 30,
    use_tracking: bool = True,
    verbose: bool = True
) -> Dict:
    """
    Enhanced video query using YOLO12 tracking for robust object understanding.
    
    Parameters
    ----------
    video_path : str
        Path to the video file
    query : str
        Natural language question about the video
    target_objects : List[str], optional
        Specific objects to track (improves accuracy for object-specific queries)
    fps : float
        Frames per second to sample
    max_frames : int
        Maximum frames to process
    use_tracking : bool
        Whether to use YOLO tracking for object persistence
    verbose : bool
        Print progress information
        
    Returns
    -------
    Dict with answer, tracking data, and frame results
    """
    
    # 1. Get tracking data if enabled
    tracking_context = ""
    tracking_data = None
    motion_info = None
    is_motion = _is_motion_query(query)
    
    if use_tracking:
        try:
            tracker = get_video_tracker()
            
            # Track all objects or specific targets
            if target_objects:
                all_tracks = {}
                for obj in target_objects:
                    obj_tracking = tracker.track_video(video_path, target_object=obj)
                    all_tracks[obj] = obj_tracking
                tracking_data = all_tracks
            else:
                tracking_data = tracker.track_video(video_path)
            
            # --- Motion analysis ---
            if is_motion:
                if target_objects and isinstance(tracking_data, dict) and 'tracks' not in tracking_data:
                    # Merge motion info from all target-object tracking runs
                    motion_info = {}
                    for obj, data in tracking_data.items():
                        motion_info.update(tracker.analyze_motion(data))
                else:
                    motion_info = tracker.analyze_motion(tracking_data)
                
                if verbose:
                    moving = [tid for tid, mi in motion_info.items() if mi['status'] == 'moving']
                    static = [tid for tid, mi in motion_info.items() if mi['status'] == 'static']
                    print("=" * 80)
                    print("MOTION ANALYSIS:")
                    print(f"  Motion-related query detected: yes")
                    print(f"  MOVING objects: {len(moving)}  |  STATIC objects: {len(static)}")
                    for tid, mi in motion_info.items():
                        print(f"    Track {tid} ({mi['class']}): {mi['status'].upper()} "
                              f"(avg disp/frame={mi['avg_displacement_per_frame']} px, "
                              f"norm={mi.get('normalised_avg_displacement', 'N/A')})")
                    print("=" * 80)
            
            # Build tracking context for the LLM
            tracking_context = _build_tracking_context(tracking_data, target_objects,
                                                       motion_info=motion_info)
            
            if verbose:
                print("=" * 80)
                print("TRACKING DATA:")
                if target_objects:
                    for obj, data in tracking_data.items():
                        print(f"  {obj}: {data['summary']['total_tracks']} tracks across {data['summary']['total_frames']} frames")
                else:
                    print(f"  Total tracks: {tracking_data['summary']['total_tracks']}")
                    print(f"  Unique classes: {tracking_data['summary']['unique_classes']}")
                print("=" * 80)
        except Exception as e:
            if verbose:
                print(f"Warning: YOLO tracking failed ({e}), falling back to standard analysis")
            tracking_context = ""
    
    # 2. Extract frames for visual analysis
    frames, timestamps = extract_frames(video_path, fps, max_frames)
    
    if verbose:
        print(f"Extracted {len(frames)} frames for analysis")
    
    # 3. Generate code with tracking context
    model_name_codex = 'codellama' if config.codex.model == 'codellama' else 'codex'
    codex = partial(forward, model_name=model_name_codex, queues=[queues_in, None])
    
    with open(config.codex.prompt) as f:
        base_prompt = f.read().strip()
    
    # Add tracking info to context
    extra_context = ""
    if tracking_context:
        extra_context = f"\n# Available tracking data:\n{tracking_context}\n"
    
    code = codex(
        prompt=query,
        base_prompt=base_prompt,
        input_type="image",
        extra_context=extra_context
    )
    
    if isinstance(code, list):
        code = code[0]
    
    if verbose:
        print("=" * 80)
        print("GENERATED CODE:")
        print(code)
        print("=" * 80)
    
    # 4. Run code on frames with tracking-enhanced context
    frame_results = []
    executed_code = None
    
    for i, frame in enumerate(frames):
        frame_query = rewrite_query_for_frame(query)
        
        # Add tracking context for this frame
        frame_tracking = None
        if tracking_data and not target_objects:
            if i < len(tracking_data['frame_detections']):
                frame_tracking = tracking_data['frame_detections'][i]
        
        result, full_code = run_program(
            parameters=[code, i, frame, None, frame_query],
            queues_in_=queues_in,
            input_type_="image"
        )
        
        # Capture the full executed code (same for every frame, just save once)
        if executed_code is None:
            executed_code = full_code
        
        frame_results.append({
            "frame_idx": i,
            "timestamp": timestamps[i],
            "result": result,
            "tracking": frame_tracking
        })
        
        if verbose:
            print(f"Frame {i} (t={timestamps[i]:.2f}s): {result}")
    
    # 5. Aggregate with tracking-aware prompt
    aggregation_prompt = _build_aggregation_prompt(
        query, frame_results, tracking_context,
        motion_info=motion_info, is_motion=is_motion
    )
    
    final_answer = forward(
        model_name="gpt3_general",
        prompt=aggregation_prompt,
        queues=[queues_in, None]
    )
    
    return {
        "answer": final_answer.strip(),
        "frame_results": frame_results,
        "tracking_data": tracking_data,
        "num_frames": len(frames),
        "code": code,
        "executed_code": executed_code or code
    }


def _build_tracking_context(tracking_data: Dict, target_objects: Optional[List[str]] = None,
                            motion_info: Dict = None) -> str:
    """Build a text context from tracking data for the LLM.

    If *motion_info* is provided (output of VideoTracker.analyze_motion),
    each track line will include a (MOVING) or (STATIC) annotation.
    """
    lines = []

    def _motion_tag(tid):
        if motion_info and tid in motion_info:
            return f" [{motion_info[tid]['status'].upper()}]"
        return ""

    if target_objects and isinstance(tracking_data, dict) and 'tracks' not in tracking_data:
        # Multiple target objects
        for obj, data in tracking_data.items():
            summary = data['summary']
            lines.append(f"# Object '{obj}':")
            lines.append(f"#   - Detected in {summary['total_tracks']} distinct track(s)")
            lines.append(f"#   - Appears across {sum(summary['objects_per_frame'])} frame-detections")

            for track_id, track_info in data['tracks'].items():
                appearances = track_info['appearances']
                if len(appearances) > 0:
                    start_frame = appearances[0]['frame_idx']
                    end_frame = appearances[-1]['frame_idx']
                    tag = _motion_tag(track_id)
                    lines.append(f"#   - Track {track_id}{tag}: frames {start_frame}-{end_frame} ({len(appearances)} appearances)")
    else:
        # Single tracking result
        summary = tracking_data['summary']
        lines.append(f"# Video has {summary['total_frames']} frames")
        lines.append(f"# Detected object classes: {', '.join(summary['unique_classes'])}")
        lines.append(f"# Total tracked objects: {summary['total_tracks']}")

        if motion_info:
            moving = [tid for tid, mi in motion_info.items() if mi['status'] == 'moving']
            static = [tid for tid, mi in motion_info.items() if mi['status'] == 'static']
            lines.append(f"# MOVING objects: {len(moving)}  |  STATIC objects: {len(static)}")

        for track_id, track_info in list(tracking_data['tracks'].items())[:10]:
            appearances = track_info['appearances']
            if len(appearances) > 0:
                start_frame = appearances[0]['frame_idx']
                end_frame = appearances[-1]['frame_idx']
                tag = _motion_tag(track_id)
                lines.append(f"# {track_info['class']} (track {track_id}){tag}: frames {start_frame}-{end_frame}")

    return '\n'.join(lines)


def _build_aggregation_prompt(query: str, frame_results: List[Dict], tracking_context: str,
                               motion_info: Dict = None, is_motion: bool = False) -> str:
    """Build the aggregation prompt for final answer synthesis."""

    prompt_parts = ["I analyzed a video using two methods: YOLO object tracking and ViperGPT frame-by-frame visual analysis.\n"]

    if tracking_context:
        prompt_parts.append("=== METHOD 1: YOLO Object Tracking ===")
        prompt_parts.append("(Tracks unique objects across the full video using persistent IDs.)")
        if is_motion:
            prompt_parts.append("(Each track is annotated as [MOVING] or [STATIC] based on positional displacement.)")
        prompt_parts.append(tracking_context.replace('#', '-'))
        prompt_parts.append("")

    # If motion analysis produced a summary, include it prominently
    if is_motion and motion_info:
        moving_objs = {tid: mi for tid, mi in motion_info.items() if mi['status'] == 'moving'}
        static_objs = {tid: mi for tid, mi in motion_info.items() if mi['status'] == 'static'}
        prompt_parts.append("=== MOTION ANALYSIS SUMMARY ===")
        prompt_parts.append(f"Objects classified as MOVING (significant displacement across frames): {len(moving_objs)}")
        for tid, mi in moving_objs.items():
            prompt_parts.append(f"  - Track {tid} ({mi['class']}): avg displacement/frame = {mi['avg_displacement_per_frame']} px")
        prompt_parts.append(f"Objects classified as STATIC (little to no displacement): {len(static_objs)}")
        for tid, mi in static_objs.items():
            prompt_parts.append(f"  - Track {tid} ({mi['class']}): avg displacement/frame = {mi['avg_displacement_per_frame']} px")
        prompt_parts.append("")

    prompt_parts.append("=== METHOD 2: ViperGPT Frame-by-Frame Visual Analysis ===")
    prompt_parts.append(f"(Each frame was analyzed with the generated code to answer: '{query}')")
    prompt_parts.append(f"The per-frame results below are the direct answers from the visual model:")
    for r in frame_results:
        tracking_info_str = ""
        if r.get('tracking') and r['tracking'].get('detections'):
            detections = r['tracking']['detections']
            if detections:
                objs = [f"{d['class']}(id:{d['track_id']})" for d in detections[:5]]
                tracking_info_str = f" [YOLO detections in this frame: {', '.join(objs)}]"
        prompt_parts.append(f"  Frame {r['frame_idx']} (t={r['timestamp']:.2f}s): answer={r['result']}{tracking_info_str}")

    prompt_parts.append("")
    prompt_parts.append(f"Original question: {query}")
    prompt_parts.append("")
    prompt_parts.append("Instructions for answering:")
    prompt_parts.append("1. Both methods above provide valid evidence. Do NOT ignore or contradict either one.")
    prompt_parts.append("2. The YOLO tracking gives unique object counts (same track_id = same object across frames).")
    prompt_parts.append("3. The frame-by-frame 'answer' values are the visual model's direct responses to the question for each frame.")
    if is_motion:
        prompt_parts.append("4. **CRITICAL**: The question is about objects that are MOVING / PASSING / WALKING etc.")
        prompt_parts.append("   Only count objects marked as [MOVING] in the tracking data.")
        prompt_parts.append("   Objects marked [STATIC] are stationary (e.g. parked cars, sitting people) and must NOT be counted for this motion-related question.")
        prompt_parts.append("5. The MOTION ANALYSIS SUMMARY is the most reliable source for this kind of question.")
        prompt_parts.append("6. Be concise and give a clear final answer based primarily on MOVING objects.")
    else:
        prompt_parts.append("4. Combine both sources of evidence to give the most accurate answer.")
        prompt_parts.append("5. Be concise and give a clear final answer.")

    return '\n'.join(prompt_parts)


def track_and_count_objects(
    video_path: str,
    target_object: str,
    verbose: bool = True
) -> Dict:
    """
    Count unique instances of an object in a video using tracking.
    
    Parameters
    ----------
    video_path : str
        Path to the video
    target_object : str
        Object class to count (e.g., 'person', 'car')
    verbose : bool
        Print progress
        
    Returns
    -------
    Dict with count, tracks, and timeline
    """
    tracker = get_video_tracker()
    tracking_data = tracker.track_video(video_path, target_object=target_object)
    timeline = tracker.get_object_timeline(video_path, target_object)
    
    result = {
        "object": target_object,
        "unique_count": len(tracking_data['tracks']),
        "total_appearances": sum(tracking_data['summary']['objects_per_frame']),
        "timeline": timeline,
        "tracks": tracking_data['tracks']
    }
    
    if verbose:
        print(f"Found {result['unique_count']} unique {target_object}(s)")
        print(f"Total appearances across frames: {result['total_appearances']}")
        for entry in timeline:
            print(f"  Track {entry['track_id']}: frames {entry['start_frame']}-{entry['end_frame']} "
                  f"(confidence: {entry['avg_confidence']:.2f})")
    
    return result


def find_object_moments(
    video_path: str,
    target_object: str,
    video_fps: float = None,
    verbose: bool = True
) -> List[Dict]:
    """
    Find timestamps when a specific object appears/disappears.
    
    Parameters
    ----------
    video_path : str
        Path to the video
    target_object : str
        Object to find
    video_fps : float
        Video FPS (auto-detected if None)
    verbose : bool
        Print progress
        
    Returns
    -------
    List of moment dicts with start_time, end_time, track_id
    """
    # Get video FPS if not provided
    if video_fps is None:
        vr = decord.VideoReader(video_path, ctx=cpu(0))
        video_fps = vr.get_avg_fps()
    
    tracker = get_video_tracker()
    timeline = tracker.get_object_timeline(video_path, target_object)
    
    moments = []
    for entry in timeline:
        moment = {
            "track_id": entry['track_id'],
            "class": entry['class'],
            "start_frame": entry['start_frame'],
            "end_frame": entry['end_frame'],
            "start_time": entry['start_frame'] / video_fps,
            "end_time": entry['end_frame'] / video_fps,
            "duration": (entry['end_frame'] - entry['start_frame']) / video_fps,
            "avg_confidence": entry['avg_confidence']
        }
        moments.append(moment)
        
        if verbose:
            print(f"{target_object} (track {moment['track_id']}): "
                  f"{moment['start_time']:.2f}s - {moment['end_time']:.2f}s "
                  f"(duration: {moment['duration']:.2f}s)")
    
    return moments


def save_tracking_results(
    video_path: str,
    output_dir: str = 'yolo_outputs',
    target_object: str = None
) -> str:
    """
    Run tracking and save results to JSON.
    
    Parameters
    ----------
    video_path : str
        Path to the video
    output_dir : str
        Directory to save results
    target_object : str
        Specific object to track (optional)
        
    Returns
    -------
    Path to the saved JSON file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    tracker = get_video_tracker()
    tracking_data = tracker.track_video(video_path, target_object=target_object)
    
    # Convert tracking data to JSON-serializable format
    json_data = {
        'video_path': video_path,
        'target_object': target_object,
        'summary': tracking_data['summary'],
        'tracks': {}
    }
    
    for track_id, track_info in tracking_data['tracks'].items():
        json_data['tracks'][str(track_id)] = {
            'class': track_info['class'],
            'appearances': track_info['appearances']
        }
    
    # Generate output filename
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    suffix = f"_{target_object}" if target_object else ""
    output_path = os.path.join(output_dir, f"{video_name}{suffix}_tracking.json")
    
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"Tracking results saved to: {output_path}")
    return output_path


# -----------------------------
# Save video results (like main_batch does for images)
# -----------------------------
def save_video_results(
    result: Dict,
    video_path: str,
    query: str,
    results_dir: str = "results",
) -> str:
    """
    Save video query results to a CSV file in the same format as image results,
    including the full executed code for explainability.

    Parameters
    ----------
    result : dict
        Output of query_video_with_tracking / query_video
    video_path : str
        Path to the source video
    query : str
        The original query string
    results_dir : str
        Directory to write the CSV into

    Returns
    -------
    str  path to the saved CSV file
    """
    results_dir = pathlib.Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Choose next available filename (results_video_0.csv, results_video_1.csv, ...)
    existing = list(results_dir.glob("results_video_*.csv"))
    if len(existing) == 0:
        idx = 0
    else:
        idx = max(
            int(f.stem.split("_")[-1])
            for f in existing
            if f.stem.split("_")[-1].isnumeric()
        ) + 1
    filename = f"results_video_{idx}.csv"

    # ----- Build per-frame rows (one row per frame, matching image CSV schema) -----
    rows = []
    for fr in result.get("frame_results", []):
        rows.append({
            "result": str(fr.get("result", "")),
            "answer": "",                                   # ground truth (empty for ad-hoc queries)
            "code": result.get("executed_code", result.get("code", "")),
            "id": fr.get("frame_idx", ""),
            "query": query,
            "img_path": video_path,
            "possible_answers": "",
            "timestamp": fr.get("timestamp", ""),
            "frame_idx": fr.get("frame_idx", ""),
        })

    # Add a summary row for the aggregated final answer
    rows.append({
        "result": result.get("answer", ""),
        "answer": "",
        "code": result.get("executed_code", result.get("code", "")),
        "id": "final",
        "query": query,
        "img_path": video_path,
        "possible_answers": "",
        "timestamp": "aggregated",
        "frame_idx": "aggregated",
    })

    df = pd.DataFrame(rows)
    save_path = results_dir / filename
    df.to_csv(save_path, index=False, encoding="utf-8")
    return str(save_path)


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Video Query with YOLO12 Tracking")
    parser.add_argument("video_path", help="Path to the video file")
    parser.add_argument("query", nargs="*", help="Query about the video")
    parser.add_argument("--mode", choices=["query", "track", "count", "moments", "save"],
                        default="query", help="Operation mode")
    parser.add_argument("--object", "-o", type=str, help="Target object for tracking")
    parser.add_argument("--fps", type=float, default=2.0, help="Frames per second to sample")
    parser.add_argument("--max-frames", type=int, default=30, help="Maximum frames to process")
    parser.add_argument("--no-tracking", action="store_true", help="Disable YOLO tracking")
    parser.add_argument("--output-dir", default="yolo_outputs", help="Output directory for saved results")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress verbose output")
    parser.add_argument("--no-save", action="store_true", help="Do not save results to CSV")
    
    args = parser.parse_args()
    
    verbose = not args.quiet
    query = " ".join(args.query) if args.query else ""
    
    if args.mode == "query":
        if not query:
            print("Error: Query is required for 'query' mode")
            sys.exit(1)
        
        target_objects = [args.object] if args.object else None
        
        result = query_video_with_tracking(
            args.video_path,
            query,
            target_objects=target_objects,
            fps=args.fps,
            max_frames=args.max_frames,
            use_tracking=not args.no_tracking,
            verbose=verbose
        )
        
        # ---- Explainability: show the full executed code ----
        print("\n" + "=" * 80)
        print("EXECUTED CODE (explainability):")
        print("=" * 80)
        executed_code = result.get("executed_code", result.get("code", ""))
        print(executed_code)
        print("=" * 80)

        # ---- Per-frame results summary ----
        print("\nPER-FRAME RESULTS:")
        print("-" * 80)
        for fr in result.get("frame_results", []):
            ts = fr.get("timestamp", 0)
            print(f"  Frame {fr['frame_idx']:>3d}  (t={ts:6.2f}s) => {fr['result']}")
        print("-" * 80)

        # ---- Final answer ----
        print("\nFINAL ANSWER:")
        print(result["answer"])

        # ---- Save results CSV (like images) ----
        if not args.no_save:
            csv_path = save_video_results(result, args.video_path, query)
            print(f"\nResults saved to: {csv_path}")
        
    elif args.mode == "track":
        tracker = get_video_tracker()
        tracking_data = tracker.track_video(args.video_path, target_object=args.object)
        
        print(f"\nTracking Summary:")
        print(f"  Total frames: {tracking_data['summary']['total_frames']}")
        print(f"  Total tracks: {tracking_data['summary']['total_tracks']}")
        print(f"  Unique classes: {tracking_data['summary']['unique_classes']}")
        
        print("\nTracks:")
        for track_id, track_info in tracking_data['tracks'].items():
            appearances = track_info['appearances']
            if appearances:
                print(f"  Track {track_id} ({track_info['class']}): "
                      f"frames {appearances[0]['frame_idx']}-{appearances[-1]['frame_idx']} "
                      f"({len(appearances)} appearances)")
        
    elif args.mode == "count":
        if not args.object:
            print("Error: --object is required for 'count' mode")
            sys.exit(1)
        
        result = track_and_count_objects(args.video_path, args.object, verbose=verbose)
        print(f"\nTotal unique {args.object}(s): {result['unique_count']}")
        
    elif args.mode == "moments":
        if not args.object:
            print("Error: --object is required for 'moments' mode")
            sys.exit(1)
        
        moments = find_object_moments(args.video_path, args.object, verbose=verbose)
        print(f"\nFound {len(moments)} appearance(s) of '{args.object}'")
        
    elif args.mode == "save":
        output_path = save_tracking_results(
            args.video_path,
            output_dir=args.output_dir,
            target_object=args.object
        )
        print(f"Results saved to: {output_path}")
