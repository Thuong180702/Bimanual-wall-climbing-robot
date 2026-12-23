"""The legs stay off the wall (plan D2): a leg that touches a wall or a rung ends the episode.

The real robot's legs only swing in the air -- to throw its weight, to shift its centre of
mass -- and nothing in its scene collides them with the world (their geoms are contype 2,
the world's 1). So the rule is geometry, not force: every physics substep, is any leg
collision geom inside a wall, or inside a rung's capsule?

Each leg geom is a convex polytope in its body's frame, round it: the planes of its convex
hull (a cylinder's: the SIDES-gon prism round it), those within COVER of a bigger one's
normal dropped and the rest pushed out to touch the hull. The scene's hulls have up to 948
faces; this keeps 132 at most and stands at most 3.6 mm proud of the hull, at a corner
(`LegRig.proud`).

    wall   a plane through its inner face, the normal toward the robot: a polytope is
           through it when one of its vertices is
    rung   a segment (its axis) and a radius: the polytope grown by the radius, as its
           face planes pushed out, clips the axis (Cyrus-Beck) -- exact against a face,
           up to (sqrt 2 - 1) x 15 mm = 6 mm early at an edge

Arithmetic only, `xp` = numpy or jax.numpy, so `rl.climb_task` and `rl.mjx_task` run the
same lines (as `rl.lidar`).
"""
import numpy as np, mujoco
from scipy.spatial import ConvexHull, HalfspaceIntersection

SIDES = 16       # a cylinder's prism: 1/cos(pi/16) = 2 % proud of its curve
COVER = np.radians(12.0)   # a face normal this close to a kept one is covered by it
LEG = 2          # the contype bit a leg geom carries (cad/tools/gen_real.py)
_EPS = 1e-9


def _geom_verts(m, g):
    """a mesh or cylinder geom's vertices in its body's frame"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
    else:
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER, m.geom(g).name
        r, h = m.geom_size[g][:2]
        t = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
        ring = np.stack([r / np.cos(np.pi / SIDES) * np.cos(t), r / np.cos(np.pi / SIDES) * np.sin(t)], 1)
        v = np.concatenate([np.c_[ring, np.full(SIDES, z)] for z in (-h, h)])
    return v @ R.reshape(3, 3).T + m.geom_pos[g]


def polytope(v):
    """the bounding polytope of points v (module doc): face planes n.x <= d, its vertices, and
    how far it stands proud of their hull at most"""
    h = ConvexHull(v)                                # equations: n.x + off <= 0 inside
    area = np.linalg.norm(np.cross(*(v[h.simplices[:, 1:]] - v[h.simplices[:, :1]]).transpose(1, 0, 2)), axis=1)
    left, keep = list(np.argsort(-area)), []
    while left:                                      # the biggest faces first
        keep.append(h.equations[left[0], :3])
        left = [i for i in left if h.equations[i, :3] @ keep[-1] < np.cos(COVER)]
    n = np.array(keep)
    d = (v @ n.T).max(0)
    k = HalfspaceIntersection(np.c_[n, -d], v.mean(0)).intersections
    proud = float((k @ h.equations[:, :3].T + h.equations[:, 3]).max())
    return n, d, np.unique(np.round(k, 9), axis=0), proud


class LegRig:
    """the leg geoms as arrays: vertices (G, V, 3) and face planes n.x <= d (G, F, 3), (G, F),
    in their bodies' frames, padded (a vertex repeated, a plane 0.x <= 1)"""

    def __init__(self, m, src=None):
        """the leg geoms of `src` (default `m`: the full robot, where rl.mjx_task's model may
        not carry them), on the bodies of the same names in `m`"""
        src = m if src is None else src
        geoms = [g for g in range(src.ngeom) if src.geom_contype[g] & LEG]
        V, P, self.proud = [], [], 0.0
        for g in geoms:
            n, d, k, proud = polytope(_geom_verts(src, g))
            self.proud = max(self.proud, proud)
            V.append(k)
            P.append(np.c_[n, -d])
        nv, nf = max((len(v) for v in V), default=1), max((len(p) for p in P), default=1)
        self.body = np.array([m.body(src.body(src.geom_bodyid[g]).name).id for g in geoms], int)
        self.v = np.array([np.pad(v, ((0, nv - len(v)), (0, 0)), mode='edge') for v in V]).reshape(-1, nv, 3)
        pad = lambda p: np.concatenate([p, np.tile([0.0, 0.0, 0.0, -1.0], (nf - len(p), 1))])
        P = np.array([pad(p) for p in P]).reshape(-1, nf, 4)
        self.n, self.d = P[..., :3], -P[..., 3]
        self.names = [src.geom(g).name or f'{src.body(src.geom_bodyid[g]).name}#{g}' for g in geoms]

    def __len__(self):
        return len(self.body)


def wall_faces(m):
    """every wall of a scene (geoms named wall_*) as (name, a point on its inner face, the
    unit normal toward the robot): a box's thin axis, toward the side its rungs stand proud of
    (rl.mjx_scene._layout); a plane's own z (rl.mjx_scene.c_path's walls)"""
    rungs = [m.geom_pos[g] for g in range(m.ngeom) if m.geom(g).name.startswith('rung_')]
    out = []
    for g in range(m.ngeom):
        if m.geom(g).name.startswith('wall_'):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            R, c, sz = R.reshape(3, 3), m.geom_pos[g], m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                out.append((m.geom(g).name, c.copy(), R[:, 2].copy()))
                continue
            thin = int(np.argmin(sz))
            near = min(rungs, key=lambda p: np.linalg.norm(p - c))
            n = R[:, thin] * (np.sign((near - c) @ R[:, thin]) or 1.0)
            out.append((m.geom(g).name, c + n * sz[thin], n))
    return out


def leg_touch(xp, rig, xpos, xmat, rung_c, rung_a, rung_h, rung_r, rung_ok, wall_p, wall_n):
    """is a leg in a wall or a rung? `xpos` (nbody, 3), `xmat` (nbody, 3, 3); rungs (R, 3)
    centres, unit axes, (R,) half lengths, radii and a mask; walls (W, 3) inner-face points
    and normals toward the robot. The walls and rungs go into each leg body's frame, not
    the legs out of it."""
    Rt, p = xp.swapaxes(xmat[rig.body], 1, 2), xpos[rig.body]                # world -> body, (G, 3)
    wall = ((rig.v @ (Rt @ wall_n.T))                                         # (G, V, W)
            + (p @ wall_n.T - (wall_p * wall_n).sum(-1))[:, None]).min() < 0.0
    a = Rt @ rung_a.T                                                         # (G, 3, R)
    c = Rt @ xp.swapaxes(rung_c[None] - p[:, None], 1, 2)
    s = rig.n @ a                                                             # (G, F, R)
    e = rig.d[..., None] + rung_r - rig.n @ c
    up, dn = s > _EPS, s < -_EPS
    t = e / xp.where(up | dn, s, 1.0)
    tmax = xp.minimum(rung_h, xp.where(up, t, np.inf).min(1))               # (G, R)
    tmin = xp.maximum(-rung_h, xp.where(dn, t, -np.inf).max(1))
    flat = (xp.where(up | dn, 0.0, e) >= 0.0).all(1)                        # parallel faces: inside
    rung = ((tmin <= tmax) & flat & rung_ok).any()
    return wall | rung


def _self_test():
    """a cylinder on a leg body against a wall and a rung, the numbers by hand"""
    xml = """<mujoco><worldbody>
      <geom name="wall_front" type="box" pos="0.55 0 0" size="0.05 4 3"/>
      <geom name="rung_a" type="capsule" fromto="0.3 -1 0.5 0.3 1 0.5" size="0.015"/>
      <body name="leg" pos="0 0 0"><freejoint/>
        <geom type="cylinder" size="0.05 0.1" contype="2" conaffinity="2"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    rig = LegRig(m)
    (_, wp, wn), = wall_faces(m)
    assert np.allclose(wp, [0.5, 0, 0]) and np.allclose(wn, [-1, 0, 0])
    rc, ra, rh = np.array([[0.3, 0, 0.5]]), np.array([[0.0, 1, 0]]), np.array([1.0])
    rr, ok = np.array([0.015]), np.array([True])

    def touch(x, z):
        d.qpos[:3] = x, 0, z
        mujoco.mj_forward(m, d)
        return bool(leg_touch(np, rig, d.xpos, d.xmat.reshape(-1, 3, 3), rc, ra, rh, rr, ok, wp[None], wn[None]))

    big = 0.05 / np.cos(np.pi / SIDES)
    assert not touch(0.5 - big - 0.002, 0) and touch(0.5 - big + 0.002, 0)      # the wall, at its prism
    assert not touch(0.3, 0.5 - 0.1 - 0.015 - 0.002)                           # under the rung: end cap
    assert touch(0.3, 0.5 - 0.1 - 0.015 + 0.002)
    assert not touch(0.3 - big - 0.017, 0.5) and touch(0.3 - big - 0.013, 0.5)   # beside it: the side
    assert not touch(0.0, 0.5)                                                  # far
    print("legs test: wall and rung touch within 2 mm of where they are; far is clear")

    # the robot with legs (ROBOT=real): both thighs swung from the stowed hang to -90 deg on
    # lesson 1, its front wall brought to 0.24 m behind the start rung (its own stands out of the
    # legs' reach, rl.lessons.FACE; climb_task's leg test does the same), numpy and jax.numpy
    # (rl.mjx_task's) agree at every pose, and the sweep crosses from clear to touching
    from . import ROBOT
    if ROBOT != 'real':
        return
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jp
    from .lessons import xml_path
    m = mujoco.MjModel.from_xml_path(xml_path(1))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    rig = LegRig(m)
    rungs = [g for g in range(m.ngeom) if m.geom(g).name.startswith('rung_')]
    walls = [np.array(x) for x in zip(*[f[1:] for f in wall_faces(m)])]
    walls[0][0, 0] = m.geom_pos[rungs[0], 0] + 0.24
    out = []
    for q in np.radians(np.linspace(30.0, -90.0, 61)):
        for sd in 'LR':
            d.qpos[m.joint('hip_%s_pitch' % sd).qposadr[0]] = q
        mujoco.mj_forward(m, d)
        args = (d.xpos, d.xmat.reshape(-1, 3, 3), d.geom_xpos[rungs],
                d.geom_xmat[rungs].reshape(-1, 3, 3)[:, :, 2], m.geom_size[rungs, 1],
                m.geom_size[rungs, 0], np.ones(len(rungs), bool), *walls)
        a, b = bool(leg_touch(np, rig, *args)), bool(leg_touch(jp, rig, *(jp.asarray(x) for x in args)))
        assert a == b, np.degrees(q)
        out.append(a)
    assert not out[0] and out[-1], out
    print(f"legs test, real robot: {len(rig)} leg geoms, at most {rig.proud * 1000:.1f} mm proud; "
          f"numpy = jax at 61 hip angles, touching from {np.linspace(30, -90, 61)[out.index(True)]:.0f} deg")


if __name__ == '__main__':
    _self_test()
