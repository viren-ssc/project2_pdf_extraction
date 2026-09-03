"""Pure policy for coarse reserved Granite/Chandra replica rebalancing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueueEstimate:
    """Pending plus active work and rolling successful-task service time."""

    pending: int
    active: int
    service_seconds: float

    @property
    def drain_seconds(self) -> float:
        return max(0.0, self.pending + self.active) * max(self.service_seconds, 0.001)


@dataclass
class RebalancePolicy:
    """Apply a two-observation, minimum-dwell hysteresis policy."""

    ratio: float = 2.0
    min_dwell_seconds: int = 1800
    layout: tuple[int, int] = (3, 1)
    last_transition_epoch: float = 0.0
    _candidate: tuple[int, int] | None = None
    _observations: int = 0

    def observe(
        self,
        granite: QueueEstimate,
        chandra: QueueEstimate,
        now: float,
        *,
        cpu_sealed: bool = False,
    ) -> tuple[int, int] | None:
        """Return a new layout only after hysteresis and dwell constraints."""

        g_time, c_time = granite.drain_seconds, chandra.drain_seconds
        target = self.layout
        if cpu_sealed and c_time == 0 and self.layout != (4, 0):
            target = (4, 0)
        elif cpu_sealed and g_time == 0 and self.layout != (0, 4):
            target = (0, 4)
        elif c_time and g_time >= self.ratio * c_time and self.layout != (2, 2):
            target = (2, 2)
        elif c_time and (not g_time or c_time >= self.ratio * g_time) and self.layout != (2, 2):
            target = (2, 2)
        else:
            target = self.layout

        if target == self.layout or now - self.last_transition_epoch < self.min_dwell_seconds:
            self._candidate = None
            self._observations = 0
            return None
        if target != self._candidate:
            self._candidate, self._observations = target, 1
            return None
        self._observations += 1
        if self._observations < 2:
            return None
        old = self.layout
        # Move exactly one replica per transition.
        self.layout = (
            old[0] + (1 if target[0] > old[0] else -1 if target[0] < old[0] else 0),
            old[1] + (1 if target[1] > old[1] else -1 if target[1] < old[1] else 0),
        )
        self.last_transition_epoch = now
        self._candidate, self._observations = None, 0
        return self.layout
