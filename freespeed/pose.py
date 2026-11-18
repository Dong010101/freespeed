"""World-frame absolute TCP pose adaptation for the local Flexiv/OpenPI policy.

Rotation increments are log(R_next @ R_previous.T), integrated by left
multiplication. Absolute axis-angle vectors are never subtracted or scaled.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .core import validate_actions


def validate_state(state):
    value = np.asarray(state, dtype=np.float64)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("state must be finite (7,): xyz, rotvec, gripper")
    return value


def absolute_to_increments(actions, state):
    actions = validate_actions(actions)
    state = validate_state(state)
    poses = np.vstack((state, actions))
    rotations = Rotation.from_rotvec(poses[:, 3:6])
    relative = rotations[1:] * rotations[:-1].inv()
    return np.column_stack((np.diff(poses[:, :3], axis=0), relative.as_rotvec(), actions[:, 6]))


def increments_to_absolute(actions, state):
    actions = validate_actions(actions)
    state = validate_state(state)
    rotation = Rotation.from_rotvec(state[3:6])
    rotations = []
    for delta in actions[:, 3:6]:
        rotation = Rotation.from_rotvec(delta) * rotation
        rotations.append(rotation.as_rotvec())
    return np.column_stack((state[:3] + np.cumsum(actions[:, :3], axis=0), rotations, actions[:, 6]))


def process_absolute(processor, actions, state, rate=1.0, *, method="freespeed"):
    """Return absolute targets and the delta-space processing diagnostics."""
    actions = validate_actions(actions)
    state = validate_state(state)
    horizon = processor.config.execution_horizon
    if len(actions) < horizon:
        raise ValueError(f"policy returned {len(actions)} actions, need {horizon}")
    prefix = actions[:horizon]
    result = processor.process(absolute_to_increments(prefix, state), rate, method=method)
    # Preserve the original representation as well as the geometry at 1x.
    output = prefix.copy() if result.rate == 1 else increments_to_absolute(result.actions, state)
    return output, result

