import cv2
import mediapipe as mp
import time

class AttentionTracker:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        self.total_frames = 0
        self.attentive_frames = 0
        self.start_time = time.time()
        self.alerts = []

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        self.total_frames += 1
        is_attentive = False
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            
            self.mp_draw.draw_landmarks(
                frame,
                landmarks,
                self.mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_draw.DrawingSpec(
                    color=(0, 255, 180),
                    thickness=1,
                    circle_radius=1
                )
            )
            
            is_attentive = self.check_attention(landmarks, frame.shape)
            
            if is_attentive:
                self.attentive_frames += 1
            
            status = "ATTENTIVE" if is_attentive else "DISTRACTED"
            color = (0, 220, 80) if is_attentive else (0, 60, 220)
            cv2.putText(frame, status, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        else:
            cv2.putText(frame, "NO FACE DETECTED", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 200), 2)
            self.alerts.append(f"Face not detected at {self.get_elapsed():.1f}s")
        
        score = self.get_attention_score()
        cv2.putText(frame, f"Attention: {score}%", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame, is_attentive

    def check_attention(self, landmarks, frame_shape):
        h, w = frame_shape[:2]
        nose = landmarks.landmark[1]
        nose_x = nose.x * w
        nose_y = nose.y * h
        in_center = (0.2 * w < nose_x < 0.8 * w) and (0.15 * h < nose_y < 0.85 * h)
        return in_center

    def get_attention_score(self):
        if self.total_frames == 0:
            return 0
        return round((self.attentive_frames / self.total_frames) * 100)

    def get_elapsed(self):
        return time.time() - self.start_time

    def get_session_report(self):
        score = self.get_attention_score()
        if score >= 80:
            verdict = "Highly Focused"
        elif score >= 60:
            verdict = "Mostly Focused"
        elif score >= 40:
            verdict = "Distracted"
        else:
            verdict = "Very Distracted"
        
        return {
            "attention_score": score,
            "total_frames": self.total_frames,
            "attentive_frames": self.attentive_frames,
            "duration_seconds": round(self.get_elapsed(), 1),
            "alerts": self.alerts,
            "verdict": verdict
        }