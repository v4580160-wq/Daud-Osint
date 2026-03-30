import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time
from database import find_match, add_person_if_new, get_profile
from face_tracker import FaceTracker
from hud import HUD
from auto_clicker import AutoClicker

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

class DaudOS:
    def __init__(self):
        self.mp_face = mp.solutions.face_detection
        self.face_detection = self.mp_face.FaceDetection(min_detection_confidence=0.5)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        self.frame_count = 0
        
        try:
            self.interpreter = tf.lite.Interpreter(model_path="face_model.tflite")
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.model_loaded = True
        except:
            self.model_loaded = False
        
        self.input_size = 160
        self.hud = HUD()
        self.face_tracker = FaceTracker()
        self.auto_clicker = AutoClicker(delay_seconds=2, cooldown_seconds=5, min_frames=3)
        
        self.hud.add_log("DAUD OS INIT")
        self.hud.add_log("AUTO COLLECT ON")
    
    def apply_nvd(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        frame = cv2.merge((l, a, b))
        frame = cv2.cvtColor(frame, cv2.COLOR_LAB2BGR)
        frame[:, :, 0] = 0
        frame[:, :, 2] = 0
        return frame
    
    def get_face_vector(self, face_img):
        if not self.model_loaded:
            return np.random.rand(512).astype(np.float32)
        face_img = cv2.resize(face_img, (self.input_size, self.input_size))
        face_img = (face_img.astype(np.float32) - 127.5) / 128.0
        face_img = np.expand_dims(face_img, axis=0).astype(np.float32)
        self.interpreter.set_tensor(self.input_details[0]['index'], face_img)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_details[0]['index']).flatten()
    
    def run(self):
        cap = cv2.VideoCapture(0)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            h, w, _ = frame.shape
            frame = self.apply_nvd(frame)
            
            small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            faces = self.face_detection.process(rgb)
            
            pose_result = None
            if self.frame_count % 8 == 0:
                pose_result = pose.process(rgb)
            
            detections = []
            if faces.detections:
                for det in faces.detections:
                    bbox = det.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    rw = int(bbox.width * w)
                    rh = int(bbox.height * h)
                    if x < 0 or y < 0 or x+rw > w or y+rh > h:
                        continue
                    detections.append((x, y, rw, rh))
            
            tracks = self.face_tracker.update(detections, w, h)
            blink = (self.frame_count // 5) % 2 == 0
            
            for tid, track in tracks.items():
                x, y, rw, rh = track['bbox']
                face = frame[y:y+rh, x:x+rw]
                if face.size == 0:
                    continue
                
                vec = self.get_face_vector(face)
                self.face_tracker.add_vector(tid, vec)
                name = find_match(vec)
                
                if name == "UNKNOWN":
                    avg_vec = self.face_tracker.get_avg_vector(tid)
                    frame_count = self.face_tracker.get_frame_count(tid)
                    if avg_vec is not None:
                        self.auto_clicker.request_add(
                            tid, avg_vec, frame_count,
                            lambda v: find_match(v)
                        )
                    self.hud.draw_blinking_bbox(frame, x, y, rw, rh, blink)
                else:
                    cv2.rectangle(frame, (x, y), (x+rw, y+rh), (0, 255, 0), 2)
                    profile = get_profile(name)
                    self.hud.draw_profile(frame, x, y, profile['name'], profile['social'])
            
            self.auto_clicker.update(
                lambda v: find_match(v),
                lambda v, n, s: add_person_if_new(v, n, s)
            )
            self.auto_clicker.cleanup()
            
            if pose_result:
                mp_draw.draw_landmarks(frame, pose_result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            self.hud.draw_radar(frame, w-70, 70, 50)
            cv2.rectangle(frame, (w//4, h//4), (3*w//4, 3*h//4), (0, 255, 0), 1)
            cv2.putText(frame, "AUTO", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            self.hud.draw_logs(frame, 20, h-30)
            self.hud.draw_glitch(frame)
            self.hud.draw_scanlines(frame)
            cv2.putText(frame, f"TRACKS: {len(tracks)}", (20, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 150, 0), 1)
            
            cv2.imshow('DAUD OS', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = DaudOS()
    app.run()