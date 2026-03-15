from __future__ import annotations

import torch
from typing import Union, Iterator, List, Dict, Optional

from configs import config
from image_patch import ImagePatch
from vision_processes import forward


class VideoSegment:
    """A Python class containing a set of frames represented as ImagePatch objects, as well as relevant information.
    Attributes
    ----------
    video : torch.Tensor
        A tensor of the original video.
    start : int
        An int describing the starting frame in this video segment with respect to the original video.
    end : int
        An int describing the ending frame in this video segment with respect to the original video.
    num_frames->int
        An int containing the number of frames in the video segment.

    Methods
    -------
    frame_iterator->Iterator[ImagePatch]
    trim(start, end)->VideoSegment
        Returns a new VideoSegment containing a trimmed version of the original video at the [start, end] segment.
    track_objects(target_object)->Dict
        Track objects across frames using YOLO12 with ByteTrack.
    find_object_in_video(object_name)->List[Dict]
        Find all appearances of an object with tracking.
    """

    def __init__(self, video: torch.Tensor, start: int = None, end: int = None, parent_start=0, queues=None,
                 video_path: str = None, fps: float = None):
        """Initializes a VideoSegment object by trimming the video at the given [start, end] times and stores the
        start and end times as attributes. If no times are provided, the video is left unmodified, and the times are
        set to the beginning and end of the video.

        Parameters
        -------
        video : torch.Tensor
            A tensor of the original video.
        start : int
            An int describing the starting frame in this video segment with respect to the original video.
        end : int
            An int describing the ending frame in this video segment with respect to the original video.
        video_path : str
            Optional path to the video file for YOLO tracking.
        fps : float
            Frames per second of the video.
        """

        if start is None and end is None:
            self.trimmed_video = video
            self.start = 0
            self.end = video.shape[0]  # duration
        else:
            self.trimmed_video = video[start:end]
            if start is None:
                start = 0
            if end is None:
                end = video.shape[0]
            self.start = start + parent_start
            self.end = end + parent_start

        self.num_frames = self.trimmed_video.shape[0]

        self.cache = {}
        self.queues = (None, None) if queues is None else queues
        
        # YOLO tracking support
        self.video_path = video_path
        self.fps = fps
        self._tracker = None
        self._tracking_cache = {}

        if self.trimmed_video.shape[0] == 0:
            raise Exception("VideoSegment has duration=0")
    
    @property
    def tracker(self):
        """Lazy initialization of YOLO tracker."""
        if self._tracker is None:
            try:
                from video_query import VideoTracker
                self._tracker = VideoTracker(model_path='yolo12l.pt')
            except ImportError:
                self._tracker = None
        return self._tracker

    def forward(self, model_name, *args, **kwargs):
        return forward(model_name, *args, queues=self.queues, **kwargs)

    def frame_from_index(self, index) -> ImagePatch:
        """Returns the frame at position 'index', as an ImagePatch object."""
        if index < self.num_frames:
            image = self.trimmed_video[index]
        else:
            image = self.trimmed_video[-1]
        return ImagePatch(image, queues=self.queues)

    def trim(self, start: Union[int, None] = None, end: Union[int, None] = None) -> VideoSegment:
        """Returns a new VideoSegment containing a trimmed version of the original video at the [start, end]
        segment.

        Parameters
        ----------
        start : Union[int, None]
            An int describing the starting frame in this video segment with respect to the original video.
        end : Union[int, None]
            An int describing the ending frame in this video segment with respect to the original video.

        Returns
        -------
        VideoSegment
            a new VideoSegment containing a trimmed version of the original video at the [start, end]
        """
        if start is not None:
            start = max(start, 0)
        if end is not None:
            end = min(end, self.num_frames)

        return VideoSegment(self.trimmed_video, start, end, self.start, queues=self.queues,
                           video_path=self.video_path, fps=self.fps)

    def track_objects(self, target_object: str = None, confidence: float = 0.25) -> Dict:
        """
        Track objects across frames using YOLO12 with ByteTrack.
        
        Parameters
        ----------
        target_object : str
            Specific object class to track (e.g., 'person', 'car'). If None, tracks all objects.
        confidence : float
            Detection confidence threshold.
            
        Returns
        -------
        Dict containing:
            - 'tracks': Dict mapping track_id to list of appearances
            - 'summary': Tracking statistics
            - 'frame_detections': Per-frame detection data
        """
        cache_key = f"track_{target_object}_{confidence}"
        if cache_key in self._tracking_cache:
            return self._tracking_cache[cache_key]
        
        if self.tracker is None:
            # Fallback to frame-by-frame detection if tracker unavailable
            return self._track_objects_fallback(target_object, confidence)
        
        # If we have a video path, use direct video tracking
        if self.video_path:
            result = self.tracker.track_video(self.video_path, target_object=target_object)
            
            # Filter to our segment
            if self.start > 0 or self.end < result['summary']['total_frames']:
                result = self._filter_tracking_to_segment(result)
            
            self._tracking_cache[cache_key] = result
            return result
        
        # Otherwise, track frame by frame
        return self._track_objects_from_frames(target_object, confidence)
    
    def _track_objects_from_frames(self, target_object: str = None, confidence: float = 0.25) -> Dict:
        """Track objects by processing each frame individually."""
        tracks = {}
        frame_detections = []
        
        for i in range(self.num_frames):
            frame = self.trimmed_video[i]
            detections = self.tracker.detect_frame(frame, target_object=target_object)
            
            frame_data = {
                'frame_idx': i + self.start,
                'detections': []
            }
            
            for det in detections:
                # Generate pseudo track IDs based on spatial proximity
                # (Real tracking requires video file, this is a fallback)
                det['track_id'] = self._assign_pseudo_track_id(det, tracks, i)
                frame_data['detections'].append(det)
                
                tid = det['track_id']
                if tid not in tracks:
                    tracks[tid] = {
                        'class': det['class'],
                        'appearances': []
                    }
                tracks[tid]['appearances'].append({
                    'frame_idx': i + self.start,
                    'box': det['box'],
                    'confidence': det['confidence']
                })
            
            frame_detections.append(frame_data)
        
        summary = {
            'total_frames': self.num_frames,
            'total_tracks': len(tracks),
            'unique_classes': list(set(t['class'] for t in tracks.values())),
            'objects_per_frame': [len(f['detections']) for f in frame_detections]
        }
        
        return {
            'tracks': tracks,
            'frame_detections': frame_detections,
            'summary': summary
        }
    
    def _assign_pseudo_track_id(self, detection: Dict, existing_tracks: Dict, frame_idx: int) -> int:
        """Assign a pseudo track ID based on spatial proximity (fallback when no video file)."""
        import math
        
        det_center_x = (detection['box']['x1'] + detection['box']['x2']) / 2
        det_center_y = (detection['box']['y1'] + detection['box']['y2']) / 2
        
        best_track_id = None
        best_distance = float('inf')
        
        for track_id, track_data in existing_tracks.items():
            if track_data['class'] != detection['class']:
                continue
            
            # Check last appearance
            if track_data['appearances']:
                last_app = track_data['appearances'][-1]
                if last_app['frame_idx'] >= frame_idx - 2:  # Within 2 frames
                    last_center_x = (last_app['box']['x1'] + last_app['box']['x2']) / 2
                    last_center_y = (last_app['box']['y1'] + last_app['box']['y2']) / 2
                    
                    distance = math.sqrt((det_center_x - last_center_x)**2 + 
                                        (det_center_y - last_center_y)**2)
                    
                    if distance < best_distance and distance < 100:  # Max 100 pixel movement
                        best_distance = distance
                        best_track_id = track_id
        
        if best_track_id is not None:
            return best_track_id
        
        # Create new track ID
        return max(existing_tracks.keys(), default=-1) + 1
    
    def _filter_tracking_to_segment(self, tracking_data: Dict) -> Dict:
        """Filter tracking data to only include frames in this segment."""
        filtered_tracks = {}
        filtered_frame_detections = []
        
        for frame_data in tracking_data['frame_detections']:
            if self.start <= frame_data['frame_idx'] < self.end:
                filtered_frame_detections.append(frame_data)
                
                for det in frame_data['detections']:
                    tid = det['track_id']
                    if tid not in filtered_tracks:
                        orig_track = tracking_data['tracks'].get(tid, {'class': det['class'], 'appearances': []})
                        filtered_tracks[tid] = {
                            'class': orig_track['class'],
                            'appearances': []
                        }
                    filtered_tracks[tid]['appearances'].append({
                        'frame_idx': frame_data['frame_idx'],
                        'box': det['box'],
                        'center': det.get('center'),
                        'confidence': det['confidence']
                    })
        
        summary = {
            'total_frames': len(filtered_frame_detections),
            'total_tracks': len(filtered_tracks),
            'unique_classes': list(set(t['class'] for t in filtered_tracks.values())),
            'objects_per_frame': [len(f['detections']) for f in filtered_frame_detections]
        }
        
        return {
            'tracks': filtered_tracks,
            'frame_detections': filtered_frame_detections,
            'summary': summary
        }
    
    def _track_objects_fallback(self, target_object: str = None, confidence: float = 0.25) -> Dict:
        """Fallback tracking using standard object detection (no YOLO)."""
        tracks = {}
        frame_detections = []
        
        for i in range(self.num_frames):
            patch = self.frame_from_index(i)
            
            # Use existing detection method
            if target_object:
                found_patches = patch.find(target_object)
            else:
                found_patches = patch.find("object")
            
            frame_data = {
                'frame_idx': i + self.start,
                'detections': []
            }
            
            for j, fp in enumerate(found_patches):
                det = {
                    'class': target_object or 'object',
                    'confidence': 0.5,  # No confidence from find()
                    'box': {
                        'x1': fp.left,
                        'y1': fp.lower,
                        'x2': fp.right,
                        'y2': fp.upper
                    },
                    'track_id': j  # Simple track ID
                }
                frame_data['detections'].append(det)
            
            frame_detections.append(frame_data)
        
        return {
            'tracks': tracks,
            'frame_detections': frame_detections,
            'summary': {
                'total_frames': self.num_frames,
                'total_tracks': 0,
                'unique_classes': [target_object] if target_object else [],
                'objects_per_frame': [len(f['detections']) for f in frame_detections]
            }
        }

    def find_object_in_video(self, object_name: str) -> List[Dict]:
        """
        Find all appearances of an object in the video with tracking.
        
        Parameters
        ----------
        object_name : str
            Name of the object to find.
            
        Returns
        -------
        List of dicts containing frame_idx, box, track_id, confidence for each appearance.
        """
        tracking_data = self.track_objects(target_object=object_name)
        
        appearances = []
        for track_id, track_info in tracking_data['tracks'].items():
            for app in track_info['appearances']:
                appearances.append({
                    'frame_idx': app['frame_idx'],
                    'box': app['box'],
                    'track_id': track_id,
                    'class': track_info['class'],
                    'confidence': app.get('confidence', 0.5)
                })
        
        # Sort by frame index
        appearances.sort(key=lambda x: x['frame_idx'])
        return appearances

    def count_objects(self, object_name: str) -> int:
        """
        Count unique instances of an object using tracking.
        
        Parameters
        ----------
        object_name : str
            Name of the object to count.
            
        Returns
        -------
        int: Number of unique object instances (tracks).
        """
        tracking_data = self.track_objects(target_object=object_name)
        return tracking_data['summary']['total_tracks']

    def get_object_timeline(self, object_name: str) -> List[Dict]:
        """
        Get timeline of when objects appear/disappear.
        
        Parameters
        ----------
        object_name : str
            Name of the object.
            
        Returns
        -------
        List of dicts with start_frame, end_frame, track_id, duration for each track.
        """
        tracking_data = self.track_objects(target_object=object_name)
        
        timeline = []
        for track_id, track_info in tracking_data['tracks'].items():
            if track_info['appearances']:
                frames = [a['frame_idx'] for a in track_info['appearances']]
                confidences = [a.get('confidence', 0.5) for a in track_info['appearances']]
                
                entry = {
                    'track_id': track_id,
                    'class': track_info['class'],
                    'start_frame': min(frames),
                    'end_frame': max(frames),
                    'duration_frames': max(frames) - min(frames) + 1,
                    'total_appearances': len(frames),
                    'avg_confidence': sum(confidences) / len(confidences)
                }
                
                # Add time info if fps available
                if self.fps:
                    entry['start_time'] = entry['start_frame'] / self.fps
                    entry['end_time'] = entry['end_frame'] / self.fps
                    entry['duration_seconds'] = entry['duration_frames'] / self.fps
                
                timeline.append(entry)
        
        timeline.sort(key=lambda x: x['start_frame'])
        return timeline

    def select_answer(self, info: dict, question: str, options=None) -> str:
        def format_dict(x):
            if isinstance(x, dict):
                x = ''.join([f'\n\t- {k}: {format_dict(v)}' for k, v in x.items()])
            return x
        with open(config.select_answer_prompt, 'r') as f:
            prompt = f.read()
        info_formatting = '\n'.join([f"- {k}: {format_dict(v)}" for k, v in info.items()])
        prompt = prompt.format(info=info_formatting, question=question, options=options)
        answer = self.forward('gpt3_general', prompt)
        answer = answer.strip()
        return answer

    def frame_iterator(self) -> Iterator[ImagePatch]:
        """Returns an iterator over the frames in the video segment."""
        for i in range(self.num_frames):
            yield ImagePatch(self.trimmed_video[i], queues=self.queues)

    def __repr__(self):
        return "VideoSegment({}, {})".format(self.start, self.end)
