import numpy as np

def normalize_skeleton(lm):
    """
    Normalizes the skeleton keypoints.
    lm is (T, V, C) where V=50, C=3
    """
    lm = np.asarray(lm, dtype=np.float32)
    normalized = np.zeros_like(lm, dtype=np.float32)
    valid_mask = np.linalg.norm(lm, axis=-1) > 1e-6

    for t in range(lm.shape[0]):
        frame_mask = valid_mask[t]
        if not np.any(frame_mask):
            continue

        left_shoulder_valid = frame_mask[45]
        right_shoulder_valid = frame_mask[46]
        if left_shoulder_valid and right_shoulder_valid:
            center = (lm[t, 45] + lm[t, 46]) / 2.0
            scale = np.linalg.norm(lm[t, 45] - lm[t, 46])
        else:
            valid_points = lm[t, frame_mask]
            center = np.mean(valid_points, axis=0)
            centered = valid_points - center
            scale = np.max(np.linalg.norm(centered, axis=-1))

        if scale < 1e-5:
            scale = 1.0

        normalized[t, frame_mask] = (lm[t, frame_mask] - center) / scale

    return normalized
