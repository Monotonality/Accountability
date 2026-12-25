"""Debounced state machine for turning noisy per-frame labels into clean sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Transition:
    """Emitted when the confirmed state changes."""

    previous_state: str | None
    new_state: str
    ts: datetime
    previous_started_at: datetime | None


class StateDebouncer:
    """Requires `confirm_count` consecutive matching samples before switching state."""

    def __init__(self, confirm_count: int = 3) -> None:
        if confirm_count < 1:
            raise ValueError("confirm_count must be >= 1")
        self.confirm_count = confirm_count
        self.current_state: str | None = None
        self.current_started_at: datetime | None = None
        self.pending_state: str | None = None
        self.pending_count: int = 0

    def update(self, observed_state: str, ts: datetime) -> Transition | None:
        """Feed a new raw observation. Returns a Transition only on a confirmed switch."""
        if self.current_state is None:
            self.current_state = observed_state
            self.current_started_at = ts
            self.pending_state = None
            self.pending_count = 0
            return Transition(
                previous_state=None,
                new_state=observed_state,
                ts=ts,
                previous_started_at=None,
            )

        if observed_state == self.current_state:
            self.pending_state = None
            self.pending_count = 0
            return None

        if observed_state == self.pending_state:
            self.pending_count += 1
        else:
            self.pending_state = observed_state
            self.pending_count = 1

        if self.pending_count >= self.confirm_count:
            prev_state = self.current_state
            prev_started = self.current_started_at
            self.current_state = observed_state
            self.current_started_at = ts
            self.pending_state = None
            self.pending_count = 0
            return Transition(
                previous_state=prev_state,
                new_state=observed_state,
                ts=ts,
                previous_started_at=prev_started,
            )

        return None
