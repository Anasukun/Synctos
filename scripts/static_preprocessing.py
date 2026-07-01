import numpy as np

def mask_missing_keypoints(landmarks):
    # landmarks shape: (V, 3)
    return ~np.all(landmarks == 0.0, axis=-1)

def compute_geometric_features(landmarks):
    """
    Appends normalized wrist-distance to each valid node.
    """
    V, C = landmarks.shape
    geom_features = np.zeros((V, 1))
    mask = mask_missing_keypoints(landmarks)
    
    # Left Hand Wrist: 0, Right Hand Wrist: 21 (in 50-pt: Pose 33, LH 21, RH 21)
    # Our layout: LH is 0-20, RH is 21-41. (Let's assume this based on the audit)
    # Wrist distances
    if np.any(mask[0:21]) and mask[0]:
        lh_wrist = landmarks[0]
        lh_dists = np.linalg.norm(landmarks[0:21] - lh_wrist, axis=-1, keepdims=True)
        geom_features[0:21][mask[0:21]] = lh_dists[mask[0:21]]
        
    if np.any(mask[21:42]) and mask[21]:
        rh_wrist = landmarks[21]
        rh_dists = np.linalg.norm(landmarks[21:42] - rh_wrist, axis=-1, keepdims=True)
        geom_features[21:42][mask[21:42]] = rh_dists[mask[21:42]]
        
    return np.concatenate([landmarks, geom_features], axis=-1)

def apply_safe_handedness(landmarks):
    """
    Detects active hands.
    If LH only: mirror X and move to RH, clear LH.
    If RH only or Both: do nothing.
    Returns the adjusted landmarks and the handedness type.
    """
    # Our layout: LH 0-20, RH 21-41
    lh_valid = np.any(landmarks[0:21] != 0.0)
    rh_valid = np.any(landmarks[21:42] != 0.0)
    
    if lh_valid and rh_valid:
        h_type = "Both"
    elif lh_valid:
        h_type = "LH_only"
        # Mirror X: X_new = -X_old
        lh_points = np.copy(landmarks[0:21])
        lh_mask = mask_missing_keypoints(lh_points)
        lh_points[lh_mask, 0] = -lh_points[lh_mask, 0]
        # Move to RH
        landmarks[21:42] = lh_points
        # Clear LH
        landmarks[0:21] = 0.0
    elif rh_valid:
        h_type = "RH_only"
    else:
        h_type = "None"
        
    return landmarks, h_type

def center_and_normalize(landmarks):
    V, C = landmarks.shape
    processed = np.zeros((V, C))
    mask = mask_missing_keypoints(landmarks)
    
    if not np.any(mask):
        return processed
        
    valid_pts = landmarks[mask]
    
    if V == 50 and mask[49]:
        center = landmarks[49]
    else:
        center = np.mean(valid_pts, axis=0)
        
    centered_pts = valid_pts - center
    
    max_dist = np.max(np.linalg.norm(centered_pts, axis=-1))
    if max_dist > 0:
        scaled_pts = centered_pts / max_dist
    else:
        scaled_pts = centered_pts
        
    processed[mask] = scaled_pts
    return processed

def preprocess_static_sample(landmarks, target_frames=1):
    """
    Processes a sample. If it's empty, returns None.
    """
    if landmarks.ndim == 3:
        landmarks = landmarks[0]
        
    # Check if empty
    lh_valid = np.any(landmarks[0:21] != 0.0)
    rh_valid = np.any(landmarks[21:42] != 0.0)
    if not lh_valid and not rh_valid:
        return None, "None"
        
    # 1. Normalize and Center (size agnostic)
    norm_landmarks = center_and_normalize(landmarks)
    
    # 2. Handedness
    norm_landmarks, h_type = apply_safe_handedness(norm_landmarks)
    
    # 3. Geometric Features
    feature_landmarks = compute_geometric_features(norm_landmarks)
    
    if target_frames > 1:
        feature_landmarks = np.tile(feature_landmarks, (target_frames, 1, 1))
    else:
        feature_landmarks = np.expand_dims(feature_landmarks, axis=0)
        
    return feature_landmarks, h_type
