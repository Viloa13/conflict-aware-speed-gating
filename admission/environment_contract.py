"""Common action and transition preparation for actual and reference paths."""

from __future__ import annotations

from dataclasses import dataclass

from .action_mapping import (
    ActionBounds,
    apply_jerk_limit,
    normalized_to_physical,
    physical_reference_action,
)


@dataclass(frozen=True)
class EnvironmentContract:
    action_bounds: ActionBounds = ActionBounds()

    def _prepare_action(self, action, previous_acceleration):
        acceleration, steering = normalized_to_physical(action, self.action_bounds)
        acceleration = apply_jerk_limit(
            acceleration,
            previous_acceleration,
            step_length_s=self.action_bounds.step_length_s,
            max_jerk_mps3=self.action_bounds.max_jerk_mps3,
        )
        return acceleration, steering

    def prepare_paired_actions(
        self,
        normalized_actions,
        previous_accelerations,
        audited_agent_index: int,
    ):
        normalized_actions = tuple(normalized_actions)
        previous_accelerations = tuple(previous_accelerations)
        if len(normalized_actions) != len(previous_accelerations):
            raise ValueError("actions and previous accelerations must have equal length")
        if not 0 <= audited_agent_index < len(normalized_actions):
            raise IndexError("audited_agent_index is outside the action sequence")

        actual_actions = tuple(
            self._prepare_action(action, previous_acceleration)
            for action, previous_acceleration in zip(
                normalized_actions, previous_accelerations
            )
        )
        reference_actions = list(actual_actions)
        reference_acceleration = physical_reference_action()[0]
        reference_acceleration = apply_jerk_limit(
            reference_acceleration,
            previous_accelerations[audited_agent_index],
            step_length_s=self.action_bounds.step_length_s,
            max_jerk_mps3=self.action_bounds.max_jerk_mps3,
        )
        reference_actions[audited_agent_index] = (
            reference_acceleration,
            physical_reference_action()[1],
        )
        return actual_actions, tuple(reference_actions)
