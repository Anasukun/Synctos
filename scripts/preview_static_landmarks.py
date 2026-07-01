import os
import cv2
import glob
import random
import mediapipe as mp
import matplotlib.pyplot as plt

mp_holistic = mp.solutions.holistic if hasattr(mp, 'solutions') else None
if mp_holistic is None:
    from mediapipe.python.solutions import holistic as mp_holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

DATASET_DIR = r"C:\Users\anasa\OneDrive\Desktop\synctos\Datasets"
PREVIEW_OUT = r"C:\Users\anasa\OneDrive\Desktop\synctos\outputs\previews"

def preview_random_samples(num_samples=10):
    os.makedirs(PREVIEW_OUT, exist_ok=True)
    
    # Collect all images
    all_images = []
    image_extensions = {'.jpg', '.jpeg', '.png'}
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if os.path.splitext(f)[1].lower() in image_extensions:
                all_images.append(os.path.join(root, f))
                
    if not all_images:
        print("No images found.")
        return
        
    random.shuffle(all_images)
    samples = all_images[:num_samples]
    
    with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=0.5) as holistic:
        for idx, img_path in enumerate(samples):
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = holistic.process(img_rgb)
            
            # Draw landmarks
            annotated_image = img.copy()
            mp_drawing.draw_landmarks(
                annotated_image,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
            mp_drawing.draw_landmarks(
                annotated_image,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style())
            mp_drawing.draw_landmarks(
                annotated_image,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style())
                
            out_path = os.path.join(PREVIEW_OUT, f"preview_{idx}.jpg")
            cv2.imwrite(out_path, annotated_image)
            print(f"Saved preview to {out_path}")

if __name__ == "__main__":
    preview_random_samples()
