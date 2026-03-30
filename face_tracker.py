import numpy as np

class FaceTracker:
    def __init__(self, max_age_frames=10):
        self.tracks = {}
        self.next_id = 0
        self.max_age_frames = max_age_frames
    
    def update(self, detections, frame_w, frame_h):
        new_tracks = {}
        
        for bbox in detections:
            x, y, w, h = bbox
            cx = (x + w/2) / frame_w
            cy = (y + h/2) / frame_h
            
            best_id = None
            best_dist = 0.2
            
            for tid, track in self.tracks.items():
                dist = np.sqrt((cx - track['cx'])**2 + (cy - track['cy'])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid
            
            if best_id is not None:
                track = self.tracks[best_id]
                new_tracks[best_id] = {
                    'bbox': bbox,
                    'cx': cx,
                    'cy': cy,
                    'age': track['age'] + 1,
                    'frame_count': track['frame_count'] + 1,
                    'vector_sum': track.get('vector_sum', None),
                    'vector_count': track.get('vector_count', 0),
                    'avg_vector': track.get('avg_vector', None)
                }
            else:
                new_tracks[self.next_id] = {
                    'bbox': bbox,
                    'cx': cx,
                    'cy': cy,
                    'age': 1,
                    'frame_count': 1,
                    'vector_sum': None,
                    'vector_count': 0,
                    'avg_vector': None
                }
                self.next_id += 1
        
        self.tracks = new_tracks
        return self.tracks
    
    def add_vector(self, track_id, vector):
        if track_id not in self.tracks:
            return
        track = self.tracks[track_id]
        if track['vector_sum'] is None:
            track['vector_sum'] = vector.copy()
            track['vector_count'] = 1
            track['avg_vector'] = vector.copy()
        else:
            track['vector_sum'] = track['vector_sum'] + vector
            track['vector_count'] += 1
            track['avg_vector'] = track['vector_sum'] / track['vector_count']
    
    def get_avg_vector(self, track_id):
        if track_id in self.tracks:
            return self.tracks[track_id]['avg_vector']
        return None
    
    def get_frame_count(self, track_id):
        if track_id in self.tracks:
            return self.tracks[track_id]['frame_count']
        return 0