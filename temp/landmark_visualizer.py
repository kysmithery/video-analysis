import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = 'model/face_landmarker.task'

# Setup imports and paths
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Create a face landmarker instance with the video mode:
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO)

with FaceLandmarker.create_from_options(options) as landmarker:
    
    # Step 3: Load and process video
    cap = cv2.VideoCapture('input-2.mp4')  # Replace with your video path
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval_ms = int(1000 / fps)
    timestamp_ms = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB numpy array
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image_obj = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Step 4: Detect landmarks with timestamp
        results = landmarker.detect_for_video(mp_image_obj, timestamp_ms)
        timestamp_ms += frame_interval_ms
        
        # Step 5: Visualize landmarks on original frame
        if results.face_landmarks:
            for face_landmarks in results.face_landmarks:
                for landmark in face_landmarks:
                    # Convert normalized landmarks to pixel coordinates
                    h, w, _ = frame.shape
                    x_px = int(landmark.x * w)
                    y_px = int(landmark.y * h)
                    # Draw small green circles for landmarks
                    cv2.circle(frame, (x_px, y_px), 1, (0, 255, 0), -1)
        
        # Display frame
        cv2.imshow('MediaPipe Face Landmarker - Video', frame)
        
        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
