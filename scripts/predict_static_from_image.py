import argparse
import sys

# Simply pass through to the unified predict script
sys.path.append(r"C:\Users\anasa\OneDrive\Desktop\synctos")
from scripts.predict import run_static_image

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wrapper for unified predict.py static-image mode")
    parser.add_argument("--image", type=str, required=True, help="Path to static image")
    parser.add_argument("--static-type", type=str, choices=["all", "alphabet", "number", "word_action"], default="all", help="Group-aware static filtering")
    args = parser.parse_args()
    
    # Using defaults for threshold and margin
    run_static_image(args.image, threshold=0.70, margin=0.15, static_type=args.static_type)
