import pytest

from badminton_analytics.players import SlotTracker


@pytest.fixture(autouse=True)
def _tracker_without_hold(monkeypatch):
    """The tests look at what the tracker matched; holding a hidden player's last box
    (SlotTracker.HOLD_S) is tested on its own."""
    monkeypatch.setattr(SlotTracker, "HOLD_S", 0.0)
