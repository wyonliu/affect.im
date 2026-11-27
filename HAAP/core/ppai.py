"""Explicit fatigue, bandwidth and flow-protection policy."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PPAI:
    fatigue_limit: float = .65
    min_bandwidth: int = 24

    def __post_init__(self):
        if not 0 < self.fatigue_limit <= 1 or self.min_bandwidth < 1:
            raise ValueError("Invalid PPAI thresholds")

    def decide(self, *, fatigue: float, bandwidth: int, flow_locked: bool, requested: bool = False):
        if not 0 <= fatigue <= 1 or bandwidth < 0:
            raise ValueError("Invalid fatigue or bandwidth")
        if requested:
            return "respond"
        if flow_locked or fatigue >= self.fatigue_limit or bandwidth < self.min_bandwidth:
            return "queue"
        return "offer"
