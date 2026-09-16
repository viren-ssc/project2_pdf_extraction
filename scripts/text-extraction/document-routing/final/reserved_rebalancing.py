"""Pure policy for safe Granite and Chandra GPU slot rebalancing."""

from __future__ import annotations

from dataclasses import dataclass, field


MODEL_KINDS = ("chandra", "granite")


@dataclass(frozen=True)
class QueueEstimate:
    """Observed and forecast work for one model family."""

    pending: int
    active: int
    service_seconds: float
    expected_arrivals: float = 0.0
    retry_rate: float = 0.0

    @property
    def task_seconds(self) -> float:
        tasks = max(0.0, self.pending + self.active + self.expected_arrivals)
        retry_multiplier = 1.0 + max(0.0, self.retry_rate)
        return tasks * max(0.001, self.service_seconds) * retry_multiplier


@dataclass(frozen=True)
class RebalanceSettings:
    """Tunable safeguards recorded with an experiment configuration."""

    total_slots: int = 8
    minimum_slots_while_producing: int = 1
    persistence_samples: int = 5
    minimum_dwell_seconds: int = 1800
    benefit_multiplier: float = 2.0
    switch_cost_seconds: float = 300.0
    maximum_switch_failures: int = 2

    def __post_init__(self) -> None:
        if self.total_slots < 2:
            raise ValueError("Dynamic rebalancing requires at least two slots")
        if self.minimum_slots_while_producing < 1:
            raise ValueError("The producing minimum must be positive")
        if 2 * self.minimum_slots_while_producing > self.total_slots:
            raise ValueError("The producing minimum exceeds available slots")
        if self.persistence_samples < 1:
            raise ValueError("Persistence samples must be positive")
        if self.minimum_dwell_seconds < 0 or self.switch_cost_seconds < 0:
            raise ValueError("Timing safeguards cannot be negative")
        if self.benefit_multiplier < 0 or self.maximum_switch_failures < 1:
            raise ValueError("Invalid switch safeguard")


@dataclass(frozen=True)
class RebalanceDecision:
    """One permitted single-slot transition and its evidence."""

    source_model: str
    target_model: str
    old_layout: dict[str, int]
    new_layout: dict[str, int]
    desired_layout: dict[str, int]
    current_completion_seconds: float
    predicted_completion_seconds: float
    predicted_seconds_saved: float
    required_seconds_saved: float


@dataclass
class RebalancePolicy:
    """Select single-slot transitions after persistence, benefit, and dwell gates."""

    settings: RebalanceSettings = field(default_factory=RebalanceSettings)
    layout: dict[str, int] = field(
        default_factory=lambda: {"chandra": 4, "granite": 4}
    )
    last_transition_by_slot: dict[int, float] = field(default_factory=dict)
    failed_switches_by_slot: dict[int, int] = field(default_factory=dict)
    candidate_layout: dict[str, int] | None = None
    candidate_observations: int = 0

    def __post_init__(self) -> None:
        self._validate_layout(self.layout)

    def _validate_layout(self, layout: dict[str, int]) -> None:
        if set(layout) != set(MODEL_KINDS):
            raise ValueError("A layout must contain Chandra and Granite")
        if any(value < 0 for value in layout.values()):
            raise ValueError("Slot counts cannot be negative")
        if sum(layout.values()) != self.settings.total_slots:
            raise ValueError("Layout does not match the configured slot count")

    def desired_layout(
        self,
        estimates: dict[str, QueueEstimate],
        production_complete: bool,
    ) -> dict[str, int]:
        """Allocate slots proportionally to estimated remaining service time."""

        work = {kind: estimates[kind].task_seconds for kind in MODEL_KINDS}
        if production_complete and work["chandra"] == 0:
            return {"chandra": 0, "granite": self.settings.total_slots}
        if production_complete and work["granite"] == 0:
            return {"chandra": self.settings.total_slots, "granite": 0}

        minimum = self.settings.minimum_slots_while_producing
        available = self.settings.total_slots - 2 * minimum
        total_work = sum(work.values())
        if total_work <= 0:
            return dict(self.layout)
        chandra_extra = int(round(available * work["chandra"] / total_work))
        chandra_slots = min(minimum + available, max(minimum, minimum + chandra_extra))
        return {
            "chandra": chandra_slots,
            "granite": self.settings.total_slots - chandra_slots,
        }

    @staticmethod
    def completion_seconds(
        layout: dict[str, int],
        estimates: dict[str, QueueEstimate],
    ) -> float:
        drains = []
        for model_kind in MODEL_KINDS:
            work = estimates[model_kind].task_seconds
            slots = layout[model_kind]
            drains.append(float("inf") if work > 0 and slots == 0 else work / max(1, slots))
        return max(drains, default=0.0)

    def observe(
        self,
        estimates: dict[str, QueueEstimate],
        now_epoch: float,
        *,
        production_complete: bool,
        eligible_source_slots: dict[str, list[int]],
    ) -> RebalanceDecision | None:
        """Return a transition only when every policy gate is satisfied."""

        desired = self.desired_layout(estimates, production_complete)
        if desired == self.layout:
            self.candidate_layout = None
            self.candidate_observations = 0
            return None
        if desired != self.candidate_layout:
            self.candidate_layout = desired
            self.candidate_observations = 1
        else:
            self.candidate_observations += 1
        if self.candidate_observations < self.settings.persistence_samples:
            return None

        target_model = next(
            kind for kind in MODEL_KINDS if desired[kind] > self.layout[kind]
        )
        source_model = next(kind for kind in MODEL_KINDS if kind != target_model)
        candidate_slots = [
            slot
            for slot in eligible_source_slots.get(source_model, [])
            if now_epoch - self.last_transition_by_slot.get(slot, 0.0)
            >= self.settings.minimum_dwell_seconds
            and self.failed_switches_by_slot.get(slot, 0)
            < self.settings.maximum_switch_failures
        ]
        if not candidate_slots:
            return None

        new_layout = dict(self.layout)
        new_layout[source_model] -= 1
        new_layout[target_model] += 1
        current_seconds = self.completion_seconds(self.layout, estimates)
        predicted_seconds = self.completion_seconds(new_layout, estimates)
        saved = current_seconds - predicted_seconds
        required = self.settings.benefit_multiplier * self.settings.switch_cost_seconds
        if saved <= required:
            return None
        return RebalanceDecision(
            source_model=source_model,
            target_model=target_model,
            old_layout=dict(self.layout),
            new_layout=new_layout,
            desired_layout=desired,
            current_completion_seconds=current_seconds,
            predicted_completion_seconds=predicted_seconds,
            predicted_seconds_saved=saved,
            required_seconds_saved=required,
        )

    def record_success(self, slot: int, decision: RebalanceDecision, now_epoch: float) -> None:
        """Advance policy state after a service confirms the new generation."""

        self.layout = dict(decision.new_layout)
        self.last_transition_by_slot[slot] = now_epoch
        self.failed_switches_by_slot[slot] = 0
        self.candidate_layout = None
        self.candidate_observations = 0

    def record_failure(self, slot: int) -> None:
        """Count failures so a repeatedly failing slot can be frozen."""

        self.failed_switches_by_slot[slot] = (
            self.failed_switches_by_slot.get(slot, 0) + 1
        )
