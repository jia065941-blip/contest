"""Component-local legal dark-track registry for L Search Skill phase two."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable


@dataclass(frozen=True)
class LegalDarkTrack:
    target_id: int
    position: tuple[float, float, float]
    detected_step: int
    detect_from: int


@dataclass(frozen=True)
class LTrackReport:
    unit_id: int
    component_key: Hashable
    tracks: tuple[LegalDarkTrack, ...]
    active: bool = True


@dataclass(frozen=True)
class ComponentTrackView:
    component_key: Hashable
    member_ids: tuple[int, ...]
    tracks: tuple[LegalDarkTrack, ...]


class DarkTrackRegistry:
    """Retain only tracks actually received by each L and merge current components.

    Track absence or expiry never marks a target destroyed.  The registry has no
    attack/task API; it provides evidence for a later ACK-gated state machine.
    """

    def __init__(self) -> None:
        self._unit_tracks: dict[int, dict[int, LegalDarkTrack]] = {}
        self._current_components: dict[Hashable, tuple[int, ...]] = {}
        self._last_step = -1

    def step(self, step_id: int, reports: Iterable[LTrackReport]) -> None:
        if step_id <= self._last_step:
            raise ValueError("track registry steps must be strictly increasing")
        rows = tuple(reports)
        identifiers = [row.unit_id for row in rows]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("an L may submit at most one track report per step")
        components: dict[Hashable, list[int]] = {}
        for row in sorted(rows, key=lambda item: item.unit_id):
            if not row.active:
                continue
            components.setdefault(row.component_key, []).append(row.unit_id)
            memory = self._unit_tracks.setdefault(row.unit_id, {})
            for track in row.tracks:
                if track.detected_step > step_id:
                    raise ValueError("track observation step may not be in the future")
                previous = memory.get(track.target_id)
                if previous is None or (
                    track.detected_step,
                    -track.detect_from,
                    track.position,
                ) > (
                    previous.detected_step,
                    -previous.detect_from,
                    previous.position,
                ):
                    memory[track.target_id] = track
        self._current_components = {
            key: tuple(sorted(members)) for key, members in components.items()
        }
        self._last_step = step_id

    def component_view(self, component_key: Hashable) -> ComponentTrackView:
        members = self._current_components.get(component_key, ())
        newest: dict[int, LegalDarkTrack] = {}
        for unit_id in members:
            for target_id, track in self._unit_tracks.get(unit_id, {}).items():
                previous = newest.get(target_id)
                if previous is None or (
                    track.detected_step,
                    -track.detect_from,
                    track.position,
                ) > (
                    previous.detected_step,
                    -previous.detect_from,
                    previous.position,
                ):
                    newest[target_id] = track
        return ComponentTrackView(
            component_key=component_key,
            member_ids=members,
            tracks=tuple(newest[target_id] for target_id in sorted(newest)),
        )

    def acknowledged_units(self, component_key: Hashable, target_id: int) -> tuple[int, ...]:
        """Current component members that actually hold a legal record."""

        return tuple(
            unit_id
            for unit_id in self._current_components.get(component_key, ())
            if target_id in self._unit_tracks.get(unit_id, {})
        )

    def freshest_age(self, component_key: Hashable, target_id: int) -> int | None:
        """Age of the freshest component-local record, without inferring death."""

        stamps = [
            self._unit_tracks[unit_id][target_id].detected_step
            for unit_id in self._current_components.get(component_key, ())
            if target_id in self._unit_tracks.get(unit_id, {})
        ]
        return None if not stamps else self._last_step - max(stamps)
