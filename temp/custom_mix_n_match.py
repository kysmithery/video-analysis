import cv2
import numpy as np
import mediapipe as mp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)

def extract_features(video_path):
    cap = cv2.VideoCapture(video_path)
    features = {
        'blink_dists': [], 'gaze_offsets': [], 'lip_asyms': [],
        'head_vecs': [], 'brow_raises': [], 'mouth_tension': [], 'smile_feats': []
    }
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Extract all 7 raw features (same as before)
            left_eye = np.mean([[lm.x, lm.y] for lm in landmarks[33:37]])
            right_eye = np.mean([[lm.x, lm.y] for lm in landmarks[362:367]])
            blink_dist = (np.linalg.norm(left_eye - np.array([landmarks[159].x, landmarks[159].y])) + 
                          np.linalg.norm(right_eye - np.array([landmarks[386].x, landmarks[386].y]))) / 2
            features['blink_dists'].append(blink_dist)
            
            left_pupil = np.mean([[lm.x, lm.y] for lm in landmarks[468:472]])
            left_center = np.mean([[lm.x, lm.y] for lm in landmarks[33:37]])
            right_pupil = np.mean([[lm.x, lm.y] for lm in landmarks[473:477]])
            right_center = np.mean([[lm.x, lm.y] for lm in landmarks[362:372]])
            left_offset = np.linalg.norm(left_pupil - left_center)
            right_offset = np.linalg.norm(right_pupil - right_center)
            features['gaze_offsets'].append(1 - np.mean([left_offset, right_offset]))
            
            features['lip_asyms'].append(abs(landmarks[61].x - landmarks[291].x))
            
            nose_tip = np.array([landmarks[1].x, landmarks[1].y, landmarks[1].z])
            chin = np.array([landmarks[152].x, landmarks[152].y, landmarks[152].z])
            features['head_vecs'].append(np.linalg.norm(nose_tip - chin))
            
            left_brow = np.mean([lm.y for lm in landmarks[55:61]])
            right_brow = np.mean([lm.y for lm in landmarks[285:291]])
            eye_level = np.mean([lm.y for lm in landmarks[33:37]])
            features['brow_raises'].append(max(0, (left_brow + right_brow) / 2 - eye_level))
            
            features['mouth_tension'].append(landmarks[13].y - landmarks[14].y)
            
            features['smile_feats'].append(max(0, landmarks[118].y - landmarks[223].y))
    
    cap.release()
    
    for key in features:
        features[key] = np.nan_to_num(np.array(features[key]), nan=0.5).tolist()

    def dynamic_score(values, higher_is_bad=True):
        if len(values) < 5: 
            return 0.5  # NaN->0.5 makes this perfectly neutral
        values = np.array(values)
        p5, p95 = np.percentile(values, [5, 95])
        normalized = np.clip((np.mean(values) - p5) / (p95 - p5 + 1e-8), 0, 1)
        return normalized if higher_is_bad else 1 - normalized
    
    # Compute dynamic risk scores (NaN-free, neutral baseline)
    blink_risk = dynamic_score(features['blink_dists'])
    gaze_risk = 1 - dynamic_score(features['gaze_offsets'], higher_is_bad=False)
    lip_risk = dynamic_score(features['lip_asyms'])
    head_risk = dynamic_score(features['head_vecs'])
    brow_risk = dynamic_score(features['brow_raises'])
    mouth_risk = 1 - dynamic_score(features['mouth_tension'], higher_is_bad=False)
    smile_risk = 1 - dynamic_score(features['smile_feats'], higher_is_bad=False)
    
    # VIDEO-SPECIFIC weights: emphasize features that vary most
    feature_vars = [np.var(np.array(v)) for v in features.values()]
    total_var = sum(feature_vars)
    weights = [v/total_var if total_var > 0 else 1/7 for v in feature_vars]
    
    # Dynamic composite score
    risks = [blink_risk, gaze_risk, lip_risk, head_risk, brow_risk, mouth_risk, smile_risk]
    dynamic_risk = np.average(risks, weights=weights)
    
    print(f"Frame stats: {frame_count} total, {len(features['blink_dists'])} faces")
    print(f"Dynamic weights: {np.round(weights, 2)}")
    print(f"Raw risks: {[f'{r:.2f}' for r in risks]}")
    
    return dynamic_risk, risks, weights

# Lightweight dynamic model
def adaptive_classifier(risk_scores):
    median_risk = np.median(risk_scores)
    high_risk_threshold = np.percentile(risk_scores, 80)
    return median_risk

if __name__ == "__main__":
    overall_risk, individual_risks, weights = extract_features("input-2.mp4")
    final_prob = adaptive_classifier(individual_risks)
    
    print(f"\n=== DECEPTION ANALYSIS ===")
    print(f"📊 Overall Risk: {overall_risk:.3f}")
    print(f"🎯 Final Deception: {final_prob:.3f}")
    print(f"\nFeature breakdown:")
    print(f"  Blink stress:       {individual_risks[0]:.2f} (w:{weights[0]:.2f})")
    print(f"  Gaze aversion:      {individual_risks[1]:.2f} (w:{weights[1]:.2f})")
    print(f"  Lip tension:        {individual_risks[2]:.2f} (w:{weights[2]:.2f})")
    print(f"  Head fidgets:       {individual_risks[3]:.2f} (w:{weights[3]:.2f})")
    print(f"  Brow tension:       {individual_risks[4]:.2f} (w:{weights[4]:.2f})")
    print(f"  Mouth closure:      {individual_risks[5]:.2f} (w:{weights[5]:.2f})")
    print(f"  Smile authenticity: {individual_risks[6]:.2f} (w:{weights[6]:.2f})")
    
    if final_prob > 0.8:
        print("🚨 HIGH RISK - Multiple dynamic deception cues")
    elif final_prob > 0.5:
        print("⚠️  MEDIUM RISK - Unusual patterns detected")
    else:
        print("✅ LOW RISK - Behavior within normal range")
