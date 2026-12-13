"""Badminton analytics from a fixed camera: players, shuttle, hits, shuttle speed, distance.

    from badminton_analytics import LiveAnalyzer, LiveRenderer, Court, analyze_video
"""
import os

# grow CUDA memory in place instead of keeping fixed blocks per size: -17 % VRAM per session, same
# speed. Read when CUDA first allocates, so it must be set before that (a user's own value wins).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .challenge import ChallengeRecorder
from .court import Court
from .highlights import HighlightRecorder
from .live import LiveAnalyzer, LiveRenderer, LiveUpdate
from .models import ensure_weights, load_models
from .pipeline import analyze_stream, analyze_video

__version__ = "0.9.1"
__all__ = ["Court", "ChallengeRecorder", "HighlightRecorder", "LiveAnalyzer", "LiveRenderer", "LiveUpdate", "analyze_video", "analyze_stream",
           "load_models", "ensure_weights", "__version__"]
