import cv2
import numpy as np
import random

class HUD:
    def __init__(self):
        self.radar_angle = 0
        self.scanline_y = 0
        self.logs = []
    
    def add_log(self, msg):
        self.logs.append(msg)
        if len(self.logs) > 5:
            self.logs.pop(0)
    
    def draw_radar(self, frame, x, y, r):
        for rr in [r, int(r*0.7), int(r*0.4)]:
            cv2.circle(frame, (x, y), rr, (0, 255, 0), 1)
        self.radar_angle = (self.radar_angle + 3) % 360
        rad = np.radians(self.radar_angle)
        ex = int(x + r * np.cos(rad))
        ey = int(y + r * np.sin(rad))
        cv2.line(frame, (x, y), (ex, ey), (0, 255, 0), 1)
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
    
    def draw_blinking_bbox(self, frame, x, y, w, h, blink_state):
        color = (0, 255, 0) if blink_state else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        return frame
    
    def draw_profile(self, frame, x, y, name, social):
        card_w, card_h = 200, 50
        h_frame, w_frame = frame.shape[:2]
        card_x = min(x + w + 10, w_frame - card_w - 10)
        card_y = max(y - card_h - 5, 10)
        overlay = frame.copy()
        cv2.rectangle(overlay, (card_x, card_y), (card_x + card_w, card_y + card_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.rectangle(frame, (card_x, card_y), (card_x + card_w, card_y + card_h), (0, 255, 0), 1)
        cv2.putText(frame, name[:18], (card_x + 5, card_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        if social and social != "auto":
            cv2.putText(frame, social[:15], (card_x + 5, card_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 0), 1)
        return frame
    
    def draw_logs(self, frame, x, y):
        for i, msg in enumerate(self.logs):
            cv2.putText(frame, f"> {msg}", (x, y - i*20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def draw_glitch(self, frame):
        if random.randint(0, 30) > 28:
            h, w = frame.shape[:2]
            y = random.randint(0, h-10)
            cv2.line(frame, (0, y), (w, y), (0, 255, 0), 2)
    
    def draw_scanlines(self, frame):
        h, w = frame.shape[:2]
        self.scanline_y = (self.scanline_y + 2) % h
        cv2.line(frame, (0, self.scanline_y), (w, self.scanline_y), (0, 100, 0), 1)