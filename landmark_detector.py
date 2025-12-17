import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import collections
import warnings
warnings.filterwarnings("ignore")

model_path = 'model/face_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1
)

# **TRACKERS**
total_frames = 0
blink_frames = 0
smile_frames = 0
gaze_frames = 0
brow_frames = 0
lip_frames = 0
mouth_frames = 0
head_frames = 0
head_positions = collections.deque(maxlen=10)

with FaceLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture('input.mp4')
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval_ms = int(1000 / fps)
    timestamp_ms = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        total_frames += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image_obj = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        results = landmarker.detect_for_video(mp_image_obj, timestamp_ms)
        timestamp_ms += frame_interval_ms
        
        h, w, _ = frame.shape
        
        if results.face_landmarks and results.face_blendshapes:
            landmarks = results.face_landmarks[0]
            blendshape_list = results.face_blendshapes[0]
            
            # 1. BLINKING
            blink_left = blendshape_list[12].score
            blink_right = blendshape_list[13].score
            eye_closure = (blink_left + blink_right) / 2
            if eye_closure > 0.6:
                blink_frames += 1
            cv2.putText(frame, f"1.BLNK:{eye_closure:.2f}", 
                       (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # 2. GAZE (nose bridge proxy)
            try:
                nose_bridge = landmarks[6]
                right_pupil = landmarks[468] if len(landmarks) > 468 else landmarks[0]
                left_pupil = landmarks[473] if len(landmarks) > 473 else landmarks[0]
                pupil_center_x = (right_pupil.x + left_pupil.x) / 2
                gaze_deviation = abs(pupil_center_x - nose_bridge.x)
                if gaze_deviation < 0.08:
                    gaze_frames += 1
                cv2.putText(frame, f"2.GAZE: {gaze_deviation:.2f}", 
                           (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            except:
                cv2.putText(frame, "2.GAZE: 0.00", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
            
            # 3. SMILE
            smile_left = blendshape_list[34].score
            smile_right = blendshape_list[35].score
            smile_score = (smile_left + smile_right) / 2
            if smile_score > 0.3:
                smile_frames += 1
            cv2.putText(frame, f"3.SMILE: {smile_score:.2f}", 
                       (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # 4. BROW TENSION
            brow_left = blendshape_list[17].score
            brow_right = blendshape_list[18].score
            brow_tension = (brow_left + brow_right) / 2
            if brow_tension > 0.4:
                brow_frames += 1
            cv2.putText(frame, f"4.BROW: {brow_tension:.2f}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            # **5. LIP TENSION**
            lip_tension = blendshape_list[36].score  # mouthPucker
            if lip_tension > 0.6:
                lip_frames += 1
            cv2.putText(frame, f"5.LIPS: {lip_tension:.2f}", 
                       (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # **6. MOUTH CLOSURE**
            mouth_open = blendshape_list[0].score  # jawOpen
            mouth_closure = 1 - mouth_open
            if mouth_closure > 0.85:
                mouth_frames += 1
            cv2.putText(frame, f"6.MOUTH: {mouth_closure:.2f}", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            
            # 7. HEAD FIDGETS
            nose_tip = landmarks[1]
            head_moving = False
            if head_positions:
                prev_nose = head_positions[-1]
                head_move = np.sqrt((nose_tip.x - prev_nose[0])**2 + (nose_tip.y - prev_nose[1])**2)
                head_moving = head_move > 0.015
            if head_moving:
                head_frames += 1
            cv2.putText(frame, f"7.HEAD: {'MOVING' if head_moving else 'STABLE'}", 
                       (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)
            head_positions.append((nose_tip.x, nose_tip.y))
        
        else:
            for i in range(1, 8):
                cv2.putText(frame, f"{i}.:0.00", (10, 25 + (i-1)*15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        
        cv2.putText(frame, f"T:{total_frames} B:{blink_frames} S:{smile_frames}", (w-250, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        if results.face_landmarks:
            for face_landmarks in results.face_landmarks:
                for landmark in face_landmarks:
                    x_px = int(landmark.x * w)
                    y_px = int(landmark.y * h)
                    cv2.circle(frame, (x_px, y_px), 1, (0, 255, 0), -1)
        
        cv2.imshow('MediaPipe Face Analysis', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# Final report
blink_rate = blink_frames / total_frames if total_frames > 0 else 0
gaze_rate = gaze_frames / total_frames if total_frames > 0 else 0
smile_rate = smile_frames / total_frames if total_frames > 0 else 0
brow_rate = brow_frames / total_frames if total_frames > 0 else 0
lip_rate = lip_frames / total_frames if total_frames > 0 else 0
mouth_rate = mouth_frames / total_frames if total_frames > 0 else 0
head_rate = head_frames / total_frames if total_frames > 0 else 0

print("\n" + "="*60)
print("ANALYSIS REPORT")
print("="*60)
print(f"Total frames analyzed: {total_frames}")
print(f"1. Blink rate       : {blink_rate*100:.1f}% ({blink_frames}/{total_frames})")
print(f"2. Gaze center      : {gaze_rate*100:.1f}% ({gaze_frames}/{total_frames})")
print(f"3. Smile rate       : {smile_rate*100:.1f}% ({smile_frames}/{total_frames})")
print(f"4. Brow tension     : {brow_rate*100:.1f}% ({brow_frames}/{total_frames})")
print(f"5. Lip tension      : {lip_rate*100:.1f}% ({lip_frames}/{total_frames})")
print(f"6. Mouth closure    : {mouth_rate*100:.1f}% ({mouth_frames}/{total_frames})")
print(f"7. Head fidgets     : {head_rate*100:.1f}% ({head_frames}/{total_frames})")
print("-"*60)

deception_factors = np.array([
    blink_rate * 1.5,
    (1 - gaze_rate) * 1.2,
    brow_rate * 1.0,
    lip_rate * 0.8,
    head_rate * 1.3,
    (1 - smile_rate) * 0.7,
    mouth_rate * 0.9
])
risk_score = np.mean(deception_factors) * 100
risk_score = min(100, max(0, risk_score))

risk_level = "LOW" if risk_score < 30 else "MEDIUM" if risk_score < 60 else "HIGH"
print(f"\n🎯 DECEPTION RISK SCORE: {risk_score:.1f}/100 ({risk_level})")
print("="*60)
