"""Independent, observation-only L coverage-search skill.

The first version deliberately exposes search routes and coverage evidence only.
It does not choose objectives, emit attack actions, or modify the frozen CZ
policy.  See :mod:`coverage_skill` for the runtime contract.
"""

from .coverage_skill import (
    CoverageSnapshot,
    LSearchCoverageSkill,
    LUnitReport,
    LUnitStart,
    SearchCommand,
)
from .shadow_trace import LSearchShadowRecorder
from .track_registry import (
    ComponentTrackView,
    DarkTrackRegistry,
    LegalDarkTrack,
    LTrackReport,
)
from .integration import install_search_route_override, simplify_route_waypoints
from .lane_guard import LaneGuardDecision, LaneSearchGuard
from .gap_repair import ComponentGapRepair, GapRepairAssignment
from .strike_conversion import LStrikeConversionSkill, StrikeAssignment

__all__ = [
    "CoverageSnapshot",
    "LSearchCoverageSkill",
    "LUnitReport",
    "LUnitStart",
    "SearchCommand",
    "LSearchShadowRecorder",
    "ComponentTrackView",
    "DarkTrackRegistry",
    "LegalDarkTrack",
    "LTrackReport",
    "install_search_route_override",
    "simplify_route_waypoints",
    "LaneGuardDecision",
    "LaneSearchGuard",
    "ComponentGapRepair",
    "GapRepairAssignment",
    "LStrikeConversionSkill",
    "StrikeAssignment",
]
