"""Coupled two-leg setpoint guard. Coordinates in the pelvis, lengths in mm.

A separating coordinate plane between every pair of opposite-leg envelopes is
a sufficient condition for clearance. Bound movement between the measured pose
and the setpoint by arc length, separately for every link. This also covers
asynchronous intermediate joint positions within the resulting angle intervals.
"""
import json
from pathlib import Path

import numpy as np

CLEARANCE = 5.0
_CONFIG = json.loads((Path(__file__).parent / "real" / "leg-guard.json").read_text())
_OFFSETS = np.array(_CONFIG["offsets"])
_BOXES = np.array(_CONFIG["boxes"])
_PINS = np.array(_CONFIG["pins"])
_DIRECTIONS = np.vstack((np.eye(3),
    [[np.cos(a), np.sin(a), 0] for a in np.radians([15,30,45,60,75,105,120,135,150,165])],
    [[0, 2**-.5, s*2**-.5] for s in (-1,1)]))
_AXES = (2, 0, 1, 1, 1, 0)
JOINTS = tuple(name % side for side in "LR" for name in
               ("hip_%s_yaw", "hip_%s_roll", "hip_%s_pitch", "knee_%s", "ankle_%s_pitch", "ankle_%s_roll"))


def _lever_bounds():
    # Rigid boxes, plus the two capsules enclosing the articulated ankle rods.
    # Rods are enclosed by all possible crank pins and both transformed foot pins.
    lever = np.zeros((8, 6))
    for link in range(6):
        reach = np.linalg.norm(np.abs(_BOXES[link]).max(axis=0))
        for joint in reversed(range(link + 1)):
            lever[link, joint] = reach
            reach += np.linalg.norm(_OFFSETS[joint])
    for i in range(2):
        # A rod is the convex hull of balls at the endpoints. Its fixed-radius
        # balls need no rotational margin. Bounding each end's motion suffices.
        foot = np.linalg.norm(_PINS[i, 1])
        crank = np.linalg.norm(_PINS[i, 0]) + _CONFIG["crank_radius"]
        for j in reversed(range(6)):
            if j == 3:
                foot = max(foot, crank)
            lever[6+i, j] = foot
            foot += np.linalg.norm(_OFFSETS[j])
    return lever


_LEVER = _lever_bounds()


def _rotation(xp, q, axis):
    # Rodrigues for a coordinate-axis hinge, vectorized over both legs.
    u = np.eye(3)[axis]
    cross = np.cross(u, np.eye(3)).T
    c, s = xp.cos(q)[..., None, None], xp.sin(q)[..., None, None]
    return c * xp.eye(3) + (1-c) * xp.asarray(np.outer(u, u)) + s * xp.asarray(cross)


def _envelopes(xp, q):
    # Reflect the right leg into the left CAD coordinate convention first.
    q = q * xp.asarray([[1]*6, [-1, -1, 1, 1, 1, -1]])
    rotation = xp.asarray(np.stack([np.eye(3), np.diag([1,-1,1])]))
    origin = xp.zeros((2, 3))
    low, high = [], []
    for i, axis in enumerate(_AXES):
        origin = origin + rotation @ xp.asarray(_OFFSETS[i])
        rotation = rotation @ _rotation(xp, q[:, i], axis)
        lo, hi = _BOXES[i]
        projection = xp.asarray(_DIRECTIONS) @ rotation
        offset = origin @ xp.asarray(_DIRECTIONS.T)
        centre = offset + projection @ xp.asarray((lo+hi)/2)
        radius = xp.abs(projection) @ xp.asarray((hi-lo)/2)
        if i < 3:
            points = projection[..., :2] @ xp.asarray(_CONFIG["prisms"][i]).T
            zlo, zhi = projection[..., 2]*lo[2], projection[..., 2]*hi[2]
            low.append(offset + points.min(axis=-1) + xp.minimum(zlo, zhi))
            high.append(offset + points.max(axis=-1) + xp.maximum(zlo, zhi))
        else:
            low.append(centre - radius)
            high.append(centre + radius)
        if i == 3:
            crank_origin, crank_rotation = offset, projection
    for crank, foot in _PINS:
        centre = crank_origin + crank_rotation @ xp.asarray(crank)
        # Projection of a full crank circle onto each pelvis coordinate axis.
        extent = _CONFIG["crank_radius"] * xp.sqrt(crank_rotation[..., 0]**2 + crank_rotation[..., 2]**2)
        tip = offset + projection @ xp.asarray(foot)
        low.append(xp.minimum(centre-extent, tip) - _CONFIG["rod_radius"])
        high.append(xp.maximum(centre+extent, tip) + _CONFIG["rod_radius"])
    lo, hi = xp.stack(low, axis=1), xp.stack(high, axis=1)
    return lo[0], hi[0], lo[1], hi[1]


def pair_clearances(xp, measured):
    low_l, high_l, low_r, high_r = _envelopes(xp, measured.reshape(2, 6))
    return xp.maximum(low_l[:, None]-high_r, low_r-high_l[:, None]).max(axis=-1)


def guard_legs(xp, measured, requested):
    """12 values in JOINTS order, radians. Returns only geometrically allowed motion."""
    travel = requested - measured
    motion = xp.abs(travel.reshape(2, 6)) @ xp.asarray(_LEVER.T)
    closing = motion[0, :, None] + motion[1]
    room = pair_clearances(xp, measured) - CLEARANCE
    ratio = xp.where(closing > 0, room / xp.maximum(closing, 1e-12), 1.0)
    scale = xp.clip(ratio.min(), 0, 1)
    return measured + travel * scale


class ModelLegGuard:
    def __init__(self, model):
        names = [model.actuator(i).name for i in range(model.nu)]
        self.indices = np.array([names.index("act_"+j) for j in JOINTS], int) if "act_hip_L_yaw" in names else np.array([], int)
        self.address = np.array([model.joint(j).qposadr[0] for j in JOINTS], int) if len(self.indices) else self.indices

    def command(self, xp, qpos, ctrl):
        if not len(self.indices):
            return ctrl
        target = ctrl[self.indices]
        accepted = guard_legs(xp, qpos[self.address], target)
        if xp is np:
            out = np.array(ctrl, dtype=float, copy=True)
            out[self.indices] = accepted
            return out
        return ctrl.at[self.indices].set(accepted)
