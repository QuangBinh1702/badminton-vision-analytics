"""Kept for the old command line:  python run.py match.mp4 --players 2 --names "Bình;Nam"
Same as:  badminton-analytics analyze match.mp4 ..."""
import sys

from badminton_analytics.cli import main

if __name__ == "__main__":
    main(["analyze", *sys.argv[1:]])
