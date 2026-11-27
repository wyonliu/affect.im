"""Local-first reference implementation of the Human–Agent Affection Protocol."""
from haap.core.agentrank import AgentRankV2, Receipt, settle_credit
from haap.core.hama import Evidence, HAMA, KillToken, Uplink
from haap.core.ppai import PPAI
from haap.core.self_affection import ConflictDAG, MemoryUsePlan, SelfAffection
from haap.core.watchman import Observation, Watchman

__all__ = [
    "AgentRankV2", "ConflictDAG", "Evidence", "HAMA", "KillToken", "MemoryUsePlan",
    "Observation", "PPAI", "Receipt", "SelfAffection", "Uplink", "Watchman", "settle_credit",
]
