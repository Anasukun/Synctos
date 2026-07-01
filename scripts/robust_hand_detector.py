import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageOps, ImageEnhance

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def process_hands_to_tensor(results):
    """
    Translates mp.solutions.hands output into the (50, 3) tensor
    expected by the static preprocessing pipeline.
    """
    rh_data = np.zeros((21, 3))
    lh_data = np.zeros((21, 3))
    pose_data = np.zeros((8, 3)) # Always zero for Hands-only
    
    has_left = False
    has_right = False
    
    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_handedness in enumerate(results.multi_handedness):
            label = hand_handedness.classification[0].label
            hand_landmarks = results.multi_hand_landmarks[idx]
            
            data = np.zeros((21, 3))
            for i, lm in enumerate(hand_landmarks.landmark):
                data[i] = [lm.x, lm.y, lm.z]
                
            if label == 'Left' and not has_left:
                lh_data = data
                has_left = True
            elif label == 'Right' and not has_right:
                rh_data = data
                has_right = True
                
    return np.concatenate((rh_data, lh_data, pose_data)), (has_left or has_right)

def score_candidate(results):
    """
    Scores a set of multi_hand_landmarks based on bounding box size and edge clipping.
    """
    if not results.multi_hand_landmarks:
        return -9999.0
        
    total_score = 0.0
    
    for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
        conf = results.multi_handedness[idx].classification[0].score
        total_score += conf * 10
        
        xs = [lm.x for lm in hand_landmarks.landmark]
        ys = [lm.y for lm in hand_landmarks.landmark]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        area = (max_x - min_x) * (max_y - min_y)
        total_score += area * 50  # Favor larger bounding boxes
        
        # Wrist penalty
        wrist = hand_landmarks.landmark[0]
        if not (0.0 <= wrist.x <= 1.0 and 0.0 <= wrist.y <= 1.0):
            total_score -= 50
            
        # Fingertip edge clipping penalty
        for tip in [4, 8, 12, 16, 20]:
            lm = hand_landmarks.landmark[tip]
            if lm.x < 0.01 or lm.x > 0.99 or lm.y < 0.01 or lm.y > 0.99:
                total_score -= 20
                
    return total_score

def generate_variants(img_pil):
    variants = []
    variants.append((img_pil, "Original"))
    
    w, h = img_pil.size
    border_w, border_h = int(w * 0.3), int(h * 0.3)
    img_padded = ImageOps.expand(img_pil, border=(border_w, border_h, border_w, border_h), fill='black')
    variants.append((img_padded, "Padded (30%)"))
    
    img_resized = img_pil.resize((int(w*1.5), int(h*1.5)), Image.LANCZOS)
    variants.append((img_resized, "Resized (1.5x)"))
    
    img_cont = ImageEnhance.Contrast(img_pil).enhance(1.5)
    variants.append((img_cont, "Enhanced Contrast"))
    
    img_sharp = ImageEnhance.Sharpness(img_pil).enhance(2.0)
    variants.append((img_sharp, "Sharpened"))
    
    crop_w, crop_h = int(w * 0.8), int(h * 0.8)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    img_cropped = img_pil.crop((left, top, left + crop_w, top + crop_h))
    img_crop_padded = ImageOps.expand(img_cropped, border=(left, top, left, top), fill='black')
    variants.append((img_crop_padded, "Center Cropped & Padded"))
    
    img_flipped = ImageOps.mirror(img_pil)
    variants.append((img_flipped, "Horizontally Flipped"))
    
    return variants

class RobustHandDetector:
    def __init__(self, static_image_mode=True, min_detection_confidence=0.2, max_attempts=None):
        self.max_attempts = max_attempts
        self.detector = mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            model_complexity=1
        )
        
    def detect(self, img_pil, apply_correction=True):
        variants = generate_variants(img_pil)
        if self.max_attempts is not None:
            variants = variants[:self.max_attempts]
        
        best_score = -99999
        best_result = None
        best_method = None
        best_rgb = None
        
        all_attempts = []
        
        for variant_img, method_name in variants:
            rgb_arr = np.array(variant_img)
            results = self.detector.process(rgb_arr)
            
            if results.multi_hand_landmarks:
                score = score_candidate(results)
                all_attempts.append({
                    "method": method_name,
                    "score": score,
                    "results": results,
                    "rgb": rgb_arr
                })
                
                if score > best_score:
                    best_score = score
                    best_result = results
                    best_method = method_name
                    best_rgb = rgb_arr
                    
                # SHORT-CIRCUIT: If Original pass finds a hand with a decent score, break immediately!
                if method_name == "Original" and score > 0:
                    break
            else:
                all_attempts.append({
                    "method": method_name,
                    "score": -99999,
                    "results": None,
                    "rgb": rgb_arr
                })
                
        if best_result is not None:
            if apply_correction:
                if best_method == "Padded (30%)":
                    for idx, hand_landmarks in enumerate(best_result.multi_hand_landmarks):
                        for lm in hand_landmarks.landmark:
                            lm.x = lm.x * 1.6 - 0.3
                            lm.y = lm.y * 1.6 - 0.3
                elif best_method == "Horizontally Flipped":
                    for idx, hand_landmarks in enumerate(best_result.multi_hand_landmarks):
                        for lm in hand_landmarks.landmark:
                            lm.x = 1.0 - lm.x
                        label = best_result.multi_handedness[idx].classification[0].label
                        best_result.multi_handedness[idx].classification[0].label = "Right" if label == "Left" else "Left"

            raw_landmarks, _ = process_hands_to_tensor(best_result)
            return raw_landmarks, best_result, best_rgb, best_method, all_attempts
            
        return None, None, None, "Failed All Passes", all_attempts

    def close(self):
        self.detector.close()
