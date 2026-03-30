import time
import numpy as np
from collections import deque

class AutoClicker:
    def __init__(self, delay_seconds=2, cooldown_seconds=5, min_frames=3):
        self.delay = delay_seconds
        self.cooldown = cooldown_seconds
        self.min_frames = min_frames
        self.pending = {}
        self.blacklist = deque(maxlen=100)
    
    def _cosine_sim(self, v1, v2):
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    
    def is_on_cooldown(self, vector, threshold=0.7):
        now = time.time()
        for entry in self.blacklist:
            if now - entry['time'] > self.cooldown:
                continue
            if self._cosine_sim(vector, entry['vector']) > threshold:
                return True
        return False
    
    def add_to_blacklist(self, vector):
        self.blacklist.append({
            'vector': vector.copy(),
            'time': time.time()
        })
    
    def request_add(self, track_id, vector, frame_count, db_check_func):
        if frame_count < self.min_frames:
            return False
        
        if db_check_func(vector) != "UNKNOWN":
            return False
        
        if self.is_on_cooldown(vector):
            return False
        
        if track_id not in self.pending:
            self.pending[track_id] = {
                'vector': vector.copy(),
                'start_time': time.time()
            }
            return True
        return False
    
    def update(self, db_check_func, save_func):
        now = time.time()
        ready = []
        
        for track_id, data in list(self.pending.items()):
            if now - data['start_time'] >= self.delay:
                ready.append((track_id, data['vector']))
                del self.pending[track_id]
        
        for track_id, vector in ready:
            if db_check_func(vector) == "UNKNOWN":
                name = f"AUTO_{int(time.time())}"
                save_func(vector, name, "auto")
                self.add_to_blacklist(vector)
        
        return len(ready)
    
    def cleanup(self):
        now = time.time()
        to_remove = []
        for track_id, data in self.pending.items():
            if now - data['start_time'] > self.delay + 5:
                to_remove.append(track_id)
        for track_id in to_remove:
            del self.pending[track_id]