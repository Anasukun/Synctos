import numpy as np


EPS = 1e-6
RH_SLICE = slice(0, 21)
LH_SLICE = slice(21, 42)
POSE_SLICE = slice(42, 50)
RH_WRIST = 0
LH_WRIST = 21
TORSO_REF = 49


def mask_missing_keypoints(landmarks, eps=EPS):
    return np.linalg.norm(landmarks[..., :3], axis=-1) > eps


def _hand_valid_counts(landmarks):
    mask = mask_missing_keypoints(landmarks)
    return int(np.sum(mask[RH_SLICE])), int(np.sum(mask[LH_SLICE]))


def _best_static_frame(landmarks):
    if landmarks.ndim == 2:
        return landmarks
    hand_counts = []
    for frame in landmarks:
        rh_count, lh_count = _hand_valid_counts(frame)
        hand_counts.append(rh_count + lh_count)
    if not hand_counts or max(hand_counts) == 0:
        return landmarks[0] if len(landmarks) else None
    return landmarks[int(np.argmax(hand_counts))]


def _sample_frames(landmarks, target_frames):
    if landmarks.ndim == 2:
        return np.repeat(landmarks[None, ...], target_frames, axis=0)
    if len(landmarks) == target_frames:
        return landmarks
    if len(landmarks) == 0:
        return np.zeros((target_frames, 50, 3), dtype=np.float32)
    indices = np.linspace(0, len(landmarks) - 1, target_frames, dtype=int)
    return landmarks[indices]


def compute_geometric_features(landmarks):
    geom_features = np.zeros((landmarks.shape[0], 1), dtype=np.float32)
    mask = mask_missing_keypoints(landmarks)

    if mask[RH_WRIST]:
        rh_wrist = landmarks[RH_WRIST]
        rh_dists = np.linalg.norm(landmarks[RH_SLICE] - rh_wrist, axis=-1)
        rh_mask = mask[RH_SLICE]
        geom_features[RH_SLICE, 0][rh_mask] = rh_dists[rh_mask]

    if mask[LH_WRIST]:
        lh_wrist = landmarks[LH_WRIST]
        lh_dists = np.linalg.norm(landmarks[LH_SLICE] - lh_wrist, axis=-1)
        lh_mask = mask[LH_SLICE]
        geom_features[LH_SLICE, 0][lh_mask] = lh_dists[lh_mask]

    return np.concatenate([landmarks.astype(np.float32), geom_features], axis=-1)


def apply_safe_handedness(landmarks):
    adjusted = np.array(landmarks, dtype=np.float32, copy=True)
    mask = mask_missing_keypoints(adjusted)
    rh_valid = bool(np.any(mask[RH_SLICE]))
    lh_valid = bool(np.any(mask[LH_SLICE]))

    if rh_valid and lh_valid:
        return adjusted, "Both"
    if lh_valid:
        lh_points = np.copy(adjusted[LH_SLICE])
        lh_mask = mask[LH_SLICE]
        lh_points[lh_mask, 0] = -lh_points[lh_mask, 0]
        adjusted[RH_SLICE] = lh_points
        adjusted[LH_SLICE] = 0.0
        return adjusted, "LH_only"
    if rh_valid:
        return adjusted, "RH_only"
    return adjusted, "None"


def center_and_normalize(landmarks):
    processed = np.zeros_like(landmarks, dtype=np.float32)
    mask = mask_missing_keypoints(landmarks)
    if not np.any(mask):
        return processed

    valid_pts = landmarks[mask].astype(np.float32)
    if landmarks.shape[0] > TORSO_REF and mask[TORSO_REF]:
        center = landmarks[TORSO_REF].astype(np.float32)
    else:
        center = np.mean(valid_pts, axis=0)

    centered_pts = valid_pts - center
    max_dist = float(np.max(np.linalg.norm(centered_pts, axis=-1)))
    if max_dist > EPS:
        centered_pts = centered_pts / max_dist

    processed[mask] = centered_pts
    return processed


def _preprocess_frame(frame):
    if frame is None or frame.shape[0] < 42:
        return None, "None"
    if not np.all(np.isfinite(frame)):
        return None, "None"

    rh_count, lh_count = _hand_valid_counts(frame)
    if rh_count == 0 and lh_count == 0:
        return None, "None"

    normalized = center_and_normalize(frame.astype(np.float32))
    handed, h_type = apply_safe_handedness(normalized)
    return compute_geometric_features(handed), h_type


def preprocess_static_sample(landmarks, target_frames=1):
    """
    Convert static landmarks to (T, 50, 4) while preserving zero-masked missing
    keypoints. Extractors store nodes as 21 right-hand, 21 left-hand, 8 pose.
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)

    if target_frames <= 1:
        frame = _best_static_frame(landmarks)
        processed, h_type = _preprocess_frame(frame)
        if processed is None:
            return None, h_type
        return np.expand_dims(processed, axis=0), h_type

    sampled = _sample_frames(landmarks, target_frames)
    frames = []
    handedness = []
    for frame in sampled:
        processed, h_type = _preprocess_frame(frame)
        if processed is None:
            frames.append(np.zeros((50, 4), dtype=np.float32))
        else:
            frames.append(processed)
            handedness.append(h_type)

    if not handedness:
        return None, "None"

    h_type = max(set(handedness), key=handedness.count)
    return np.stack(frames).astype(np.float32), h_type
