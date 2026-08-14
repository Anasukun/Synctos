import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.predict import run_static_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Static-sign image path")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--static-type", choices=["all", "alphabet", "number", "word_action"], default="all")
    args = parser.parse_args()
    run_static_image(args.input, args.threshold, args.margin, args.static_type)


if __name__ == "__main__":
    main()
