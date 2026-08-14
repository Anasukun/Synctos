import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.predict import run_motion_burst, run_static_burst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["static", "motion"], default="static")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--margin", type=float)
    args = parser.parse_args()
    if args.mode == "static":
        run_static_burst(args.threshold, 0.15 if args.margin is None else args.margin)
    else:
        run_motion_burst(args.threshold, 0.10 if args.margin is None else args.margin)


if __name__ == "__main__":
    main()
