"""The real robot's arm stand-ins, fitted to where its arms meet a rung (rl.mjx_scene's ARM).

    ROBOT=real python -m rl.mjx_fit       # writes <robot>/mjx_arm_fit.npz, ~1 min

rl.mjx_scene draws each arm link, for the rungs, as capsules (MJX collides a capsule with a
rung exactly; with a hull or a box it invents contacts). v2's are fitted to the link's own
points (`_arm`: a capsule round the motor, one round each bracket, ARM_Q). The real robot's
links are other shapes -- an L-shaped humerus bracket, motors flatter than they are wide --
and those capsules stood 4-7 mm off the hulls where a row under the hang meets them: the
forearm's touched the row where the real forearm did not, the upper arm's missed it where
the real one bore 116-148 N, and one control step parted the two robots by 1.4e-2 rad.

So here each link's capsules (`_arm`'s, and one more inside the biggest) are moved to give
the distance to a rung its hulls give, on the rungs that come near it: the rows under the
hang of rl.mjx_check model's own scene (lesson 1, a row 0.30-0.55 m lower, the arms at
random; other seeds than the check's), a third as many lines at random round the link to
hold the shape where no row went, every end inside the link's box (2 cm out). Each side is
fitted on its own. Distances by geometry alone: a rung is a line of radius 15 mm, a hull its
points 6 mm apart and its face planes (a line through it is inside). Measured on the check's
own states: the forearm's surface p10..p90 -7.9..-0.9 -> -1.8..+0.9 mm, the upper arm's
+1.5..+6.7 -> -1.3..+1.2.
"""
import os
import numpy as np, mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from . import MODEL

FILE = os.path.join(MODEL, 'mjx_arm_fit.npz')
RR, NEAR = 0.015, 0.03          # the rung's radius; a gap past NEAR is not fitted
ROWS = ((0.30, 11), (0.35, 12), (0.45, 13), (0.55, 14))   # (row under the hang, seed)


def load():
    """{'<link>_<side>': (K, 7) capsules [p0, p1, r] in the body's frame}, or {} (v2, or unfitted)"""
    if not os.path.exists(FILE):
        return {}
    z = np.load(FILE)
    return {k: z[k] for k in z.files}


def _geometry(m, body, cage=True):
    from .mjx_scene import _surface
    b = m.body(body).id
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]
          and (cage or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE)]
    P = np.concatenate([_surface(m, g, 0.006) for g in gs])
    planes = []
    for g in gs:
        eq = ConvexHull(_surface(m, g, 0.02)).equations
        planes.append((eq[:, :3], -eq[:, 3]))                 # n.x <= d inside
    return P, planes


def _inside(planes, c, a):
    """does the line c + t a pass through one of the convex geoms (Cyrus-Beck)?"""
    out = np.zeros(len(c), bool)
    for n, d in planes:
        s, e = a @ n.T, d[None] - c @ n.T                     # t s <= e
        up, dn = s > 1e-9, s < -1e-9
        t = e / np.where(up | dn, s, 1.0)
        lo, hi = np.where(dn, t, -np.inf).max(1), np.where(up, t, np.inf).min(1)
        out |= (lo <= hi) & (np.where(up | dn, 0.0, e) >= 0).all(1)
    return out


def _gap_points(P, c, a, chunk=256):
    g = np.empty(len(c))
    for i in range(0, len(c), chunk):
        w = P[None] - c[i:i + chunk, None]
        w = w - (w * a[i:i + chunk, None]).sum(-1)[..., None] * a[i:i + chunk, None]
        g[i:i + chunk] = np.sqrt((w * w).sum(-1)).min(1)
    return g - RR


def _gap_caps(x, c, a):
    best = np.full(len(c), np.inf)
    for row in x.reshape(-1, 7):
        p0, p1, r = row[:3], row[3:6], row[6]
        u = p1 - p0
        w0 = p0[None] - c
        w0 = w0 - (w0 * a).sum(-1)[:, None] * a
        up = u[None] - (u[None] * a).sum(-1)[:, None] * a
        t = np.clip(-(w0 * up).sum(-1) / np.maximum((up * up).sum(-1), 1e-12), 0.0, 1.0)
        q = w0 + t[:, None] * up
        best = np.minimum(best, np.sqrt((q * q).sum(-1)) - abs(r))
    return best - RR


def _random_lines(P, n, rng):
    """lines through the link's surface pushed out 0-45 mm, at random directions"""
    i = rng.integers(len(P), size=n)
    out = P[i] - P.mean(0)
    out /= np.linalg.norm(out, axis=1)[:, None]
    a = rng.normal(size=(n, 3))
    a /= np.linalg.norm(a, axis=1)[:, None]
    return P[i] + out * rng.uniform(-0.01, 0.045, n)[:, None], a


def _row_lines():
    """{body: [(centre, axis)]}: the row under the hang in each arm link's frame, state by state"""
    from .estimator import NU
    from .lessons import LESSONS, OUT, _ry, scene_xml
    from .mjx_scene import ARM
    from .climb_task import ClimbTask
    lines = {f'{l}_{s}': [] for l in ARM for s in 'LR'}
    lines.update(torso_upper=[], base_link=[])          # their edge rods (rl.mjx_scene._rods)
    os.makedirs(OUT, exist_ok=True)
    for dz, seed in ROWS:
        spec = dict(LESSONS[1], title=f'lesson 1 with a row {dz} m under the hang',
                    rungs=LESSONS[1]['rungs'] + [_ry('below', -0.90, 1.50, 1.0 - dz)])
        fp = os.path.join(OUT, f'fit_below{dz:.2f}.xml')
        open(fp, 'w').write(scene_xml(spec, f'fit_below{dz:.2f}'))
        t = ClimbTask(1, visual=False, xml=fp)
        t.rng = np.random.default_rng(seed)
        m, d = t.env.model, t.env.data
        rg, r0 = m.geom('rung_below').id, m.geom('rung_start').id
        rng = np.random.default_rng(seed)
        for _ in range(8):
            t.reset()
            a = np.zeros(NU)
            for _ in range(250):
                a = np.clip(0.8 * a + 0.6 * rng.normal(0, 1, NU), -1, 1)   # rl.mjx_check's wander
                a[17:] = 0.0                                               # the legs still
                c0, a0 = d.geom_xpos[rg].copy(), d.geom_xmat[rg].reshape(3, 3)[:, 2].copy()
                for body in lines:
                    b = m.body(body).id
                    R = d.xmat[b].reshape(3, 3)
                    lines[body].append((R.T @ (c0 - d.xpos[b]), R.T @ a0))
                    if body.startswith('wrist_dev'):       # the hand's own rung too, always near it
                        lines[body].append((R.T @ (d.geom_xpos[r0] - d.xpos[b]), R.T @ d.geom_xmat[r0].reshape(3, 3)[:, 2]))
                *_, te, tr, _ = t.step(a)
                if te or tr:
                    break
        os.remove(fp)
    return lines


def fit():
    from .mjx_scene import _full, _arm, _rods
    m = _full()
    out = {}
    for body, ls in _row_lines().items():
        P, planes = _geometry(m, body)
        C, A = (np.array([x[i] for x in ls]) for i in (0, 1))
        near = np.where(_inside(planes, C, A), -0.005, _gap_points(P, C, A)) < 0.08
        if not near.any():                  # no row came near it (the pelvis): left as it was drawn
            print(f"{body:>14}: no row line near it, not fitted")
            continue
        c2, a2 = _random_lines(P, max(500, int(near.sum()) // 2), np.random.default_rng(0))
        C, A = np.r_[C[near], c2], np.r_[A[near], a2]
        w = np.r_[np.ones(near.sum()), np.full(len(c2), 0.3)]
        inside = _inside(planes, C, A)
        gt = np.where(inside, -0.005, _gap_points(P, C, A))
        caps = (_rods(m, body, fitted=False) if body in ('torso_upper', 'base_link')
                else _arm(m, body, fitted=False))
        x0 = []
        for c, ax, r, h in caps:
            x0 += list(c - ax * h) + list(c + ax * h) + [r]
        c, ax, r, h = max(caps, key=lambda z: z[2])           # one more, inside the biggest
        x0 += list(c - ax * (h + 0.3 * r) + 0.005) + list(c + ax * (h + 0.3 * r) - 0.005) + [0.7 * r]
        K = len(x0) // 7
        lo, hi = P.min(0) - 0.02, P.max(0) + 0.02
        lb, ub = np.tile(np.r_[lo, lo, 0.005], K), np.tile(np.r_[hi, hi, 0.12], K)
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

        def res(x):
            gc = _gap_caps(x, C, A)
            r = np.clip(gc, -0.01, NEAR) - np.clip(gt, -0.01, NEAR)
            r = np.where(inside, np.maximum(gc, 0.0), r)       # through the link: through a capsule too
            return w * np.where((np.minimum(gt, gc) < NEAR) | inside, r, 0.0)
        x = least_squares(res, x0, loss='soft_l1', f_scale=0.003, max_nfev=300, bounds=(lb, ub)).x
        e0, e1 = (np.abs(res(v)[:near.sum()]) * 1e3 for v in (x0, x))
        print(f"{body:>14}: {near.sum():4d} row lines near it, |gap - hull's| p90 "
              f"{np.percentile(e0, 90):4.1f} -> {np.percentile(e1, 90):4.1f} mm, {K} capsules")
        out[body] = x.reshape(-1, 7)
    # the hands are mirror images and their two fits land in different minima (the left's 19 mm proud of the
    # housing from some sides, the right's 6): the better one, by lines from every side, on both
    S = np.diag([1.0, -1.0, 1.0])
    flip = lambda x: np.c_[x[:, :3] @ S, x[:, 3:6] @ S, x[:, 6:]]
    P, planes = _geometry(m, 'wrist_dev_L')
    C, A = _random_lines(P, 4000, np.random.default_rng(1))
    gt = np.where(_inside(planes, C, A), 0.0, np.maximum(_gap_points(P, C, A), 0.0))
    err = lambda x: np.abs(np.maximum(_gap_caps(x.ravel(), C, A), 0.0) - gt) * 1e3
    best = min((out['wrist_dev_L'], flip(out['wrist_dev_R'])), key=lambda x: err(x).mean())
    out.update(wrist_dev_L=best, wrist_dev_R=flip(best))
    print(f"     wrist_dev: one side's fit on both, |gap - hull's| from every side p90 {np.percentile(err(best), 90):.1f} mm")
    out.update(fit_hips(m))
    out.update(fit_self(m))
    np.savez(FILE, **out)
    print("wrote", FILE)


def _seg_gap(P0, P1, Q0, Q1, n=15):
    """closest distance between segments P0-P1 and Q0-Q1, each row its own pair (sampled)"""
    T = np.linspace(0.0, 1.0, n)
    A = P0[:, None] + T[None, :, None] * (P1 - P0)[:, None]
    B = Q0[:, None] + T[None, :, None] * (Q1 - Q0)[:, None]
    return np.linalg.norm(A[:, :, None] - B[:, None], axis=-1).min((1, 2))


def fit_hips(m, K=2, n=41):
    """The hips against each other. Each hip yaw link hangs off the pelvis by its yaw joint
    alone, so whether they touch is a function of the two yaw angles: the hulls' distance on an
    n x n grid of them, inside the joints' ranges, and K capsules a side (the right one the
    left's mirror image) placed to give it. A box round a hull (rl.mjx_scene._leg_boxes) is 3x
    its volume here: the two met 11.7 mm deep at the hang, where the hulls are 94 mm apart.
    Measured on the grid: the hulls touch at 121 of 1681 pairs of angles, the capsules at the
    same 121, the gap within -0.3..+7.3 mm (p10..p90) wherever either is within 30 mm."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    jl, jr = m.joint('hip_L_yaw'), m.joint('hip_R_yaw')
    bl, br = m.body('hip_yaw_L').id, m.body('hip_yaw_R').id
    GL, GR = ([g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]] for b in (bl, br))
    D, pose = [], []
    for a in np.linspace(*m.jnt_range[jl.id], n):
        for b in np.linspace(*m.jnt_range[jr.id], n):
            d.qpos[jl.qposadr[0]], d.qpos[jr.qposadr[0]] = a, b
            mujoco.mj_kinematics(m, d)
            D.append(min(mujoco.mj_geomDistance(m, d, x, y, 0.2, None) for x in GL for y in GR))
            pose.append((d.xpos[bl].copy(), d.xmat[bl].reshape(3, 3).copy(),
                         d.xpos[br].copy(), d.xmat[br].reshape(3, 3).copy()))
    D = np.array(D)
    pl, Rl, pr, Rr = (np.array([p[i] for p in pose]) for i in range(4))
    S = np.diag([1.0, -1.0, 1.0])

    def gap(x):
        X, best = x.reshape(-1, 7), np.full(len(D), np.inf)
        for i in X:
            for j in X:
                a0, a1 = (pl + np.einsum('nij,j->ni', Rl, i[k:k + 3]) for k in (0, 3))
                b0, b1 = (pr + np.einsum('nij,j->ni', Rr, S @ j[k:k + 3]) for k in (0, 3))
                best = np.minimum(best, _seg_gap(a0, a1, b0, b1) - abs(i[6]) - abs(j[6]))
        return best

    def res(x):
        g = gap(x)
        return np.where(np.minimum(D, g) < NEAR, np.clip(g, -0.02, NEAR) - np.clip(D, -0.02, NEAR), 0.0)
    P, _ = _geometry(m, 'hip_yaw_L')
    rng = np.random.default_rng(0)
    lb, ub = np.tile(np.r_[P.min(0), P.min(0), 0.005], K), np.tile(np.r_[P.max(0), P.max(0), 0.15], K)
    x0 = np.clip(np.concatenate([np.r_[c - 0.02, c + 0.02, 0.04] for c in P[rng.integers(len(P), size=K)]]),
                 lb + 1e-6, ub - 1e-6)
    best = None
    for trial in range(4):                     # a few starts: the grid has local minima
        xs = x0 if trial == 0 else np.clip(x0 + rng.normal(0, 0.02, len(x0)), lb + 1e-6, ub - 1e-6)
        sol = least_squares(res, xs, loss='soft_l1', f_scale=0.003, max_nfev=200, bounds=(lb, ub))
        best = sol if best is None or sol.cost < best.cost else best
    g = gap(best.x)
    print(f"      hip_yaw: the hulls touch at {(D <= 0).sum()} of {len(D)} pairs of yaw angles, the "
          f"capsules miss {((D <= 0) & (g > 0)).sum()} and add {((g <= 0) & (D > 0)).sum()}")
    L = best.x.reshape(-1, 7)
    R = np.c_[L[:, :3] @ S, L[:, 3:6] @ S, L[:, 6:]]
    return {'hip_yaw_L': L, 'hip_yaw_R': R}


# the arms against the body: {link: its capsules}
SELF_K = dict(torso_upper=6, base_link=4, upper_arm=3, humerus_rot=3, fore_arm=2, forearm_rot=4, wrist=2, wrist_dev=2)


def fit_self(m, n=4000):
    """Capsules round each link of rl.mjx_scene.ARM_SELF for the robot against itself: at points 20-90 mm
    off the link's hulls (where another capsule's axis runs when the two touch) their distance is the
    hulls'. One side fitted, the other its mirror image. Printed: the error at those points"""
    from scipy.spatial import cKDTree
    out, S = {}, np.diag([1.0, -1.0, 1.0])
    for link, K in SELF_K.items():
        one = link in ('torso_upper', 'base_link')
        P, planes = _geometry(m, link if one else link + '_L', cage=False)     # its bars go in as they are
        if not one:                     # the two sides are mirror images in their own frames
            off = cKDTree(_geometry(m, link + '_R')[0]).query(P @ S)[0].max()
            assert off < 0.012, f"{link}: the right one is not the left's mirror image ({off * 1e3:.0f} mm)"
        rng, tree = np.random.default_rng(0), cKDTree(P)
        u = rng.normal(size=(6 * n, 3))
        X = P[rng.integers(len(P), size=len(u))] + u / np.linalg.norm(u, axis=1)[:, None] * rng.uniform(0.02, 0.09, len(u))[:, None]
        inside = np.zeros(len(X), bool)
        for nn, d in planes:
            inside |= (X @ nn.T <= d[None]).all(1)
        gt = tree.query(X)[0]
        keep = np.nonzero(~inside & (gt > 0.02))[0][:n]
        X, gt = X[keep], gt[keep]

        def gap(x):
            best = np.full(len(X), np.inf)
            for r in x.reshape(-1, 7):
                v = r[3:6] - r[:3]
                t = np.clip((X - r[:3]) @ v / max(v @ v, 1e-12), 0.0, 1.0)
                best = np.minimum(best, np.linalg.norm(X - r[:3] - t[:, None] * v, axis=1) - r[6])
            return best
        lb, ub = np.tile(np.r_[P.min(0), P.min(0), 0.008], K), np.tile(np.r_[P.max(0), P.max(0), 0.13], K)
        best = None
        for trial in range(12):
            c = P[rng.integers(len(P), size=K)]
            c = c.mean(0) + 0.6 * (c - c.mean(0))
            x0 = np.c_[c + rng.normal(0, 0.03, c.shape), c + rng.normal(0, 0.03, c.shape), np.full(K, 0.04)].ravel()
            s = least_squares(lambda x: gap(x) - gt, np.clip(x0, lb + 1e-6, ub - 1e-6), loss='soft_l1',
                              f_scale=0.004, max_nfev=150, bounds=(lb, ub))
            best = s if best is None or s.cost < best.cost else best
        e = (gap(best.x) - gt) * 1e3
        print(f"{link:>14}: {K} capsules, |gap - hull's| p50 {np.percentile(abs(e), 50):.1f} p90 "
              f"{np.percentile(abs(e), 90):.1f} mm, signed p5 {np.percentile(e, 5):+.1f} p95 {np.percentile(e, 95):+.1f}", flush=True)
        L = best.x.reshape(-1, 7)
        if one:
            out['self_' + link] = L
        else:
            out[f'self_{link}_L'], out[f'self_{link}_R'] = L, np.c_[L[:, :3] @ S, L[:, 3:6] @ S, L[:, 6:]]
    return out


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['self']:           # the arms against the body alone, the rest as it is
        from .mjx_scene import _full
        np.savez(FILE, **{**load(), **fit_self(_full())})
    else:
        fit()
