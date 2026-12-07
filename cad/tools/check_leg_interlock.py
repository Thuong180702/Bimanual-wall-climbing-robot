"""Compare embedded/host interlocks, CAD footprints and paths across joint limits."""
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "urdf"))
from leg_guard import CLEARANCE, JOINTS, ModelLegGuard, guard_legs, pair_clearances
from climbing_env import ClimbingEnv


def check_standing_trajectory():
    env = ClimbingEnv(str(ROOT / "urdf/real/scene.xml"))
    m, d, guard = env.model, env.data, env.leg_guard
    # Isolate motion from the floor and gravity. Start the arms at the CAD stand pose.
    m.opt.gravity[:] = 0
    d.qpos[:3] = [0, 0, 12]
    for side, sign in (("L", 1), ("R", -1)):
        for joint, degrees in ((f"shoulder_{side}_abduction", 8*sign), (f"elbow_{side}", -20)):
            d.qpos[m.joint(joint).qposadr] = np.radians(degrees)
            d.ctrl[m.actuator("act_"+joint).id] = np.radians(degrees)
    mujoco.mj_forward(m, d)
    request = d.ctrl.copy()
    request[guard.indices[[1, 7]]] = np.radians([-5, 5])
    feet = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("foot_"+side).id
             and m.geom_contype[g] == 2] for side in "LR"]
    assert all(len(group) == 1 for group in feet)
    minimum, envelope = np.inf, np.inf
    for _ in range(round(1/m.opt.timestep)):
        env.step(request)
        minimum = min(minimum, 1000*mujoco.mj_geomDistance(m,d,feet[0][0],feet[1][0],1.,None))
        envelope = min(envelope, pair_clearances(np,d.qpos[guard.address]).min())
    print(f"Stand, zero gravity, 1 s inward command: feet {minimum:.3f} mm, envelope {envelope:.3f} mm")
    assert minimum >= CLEARANCE and envelope >= CLEARANCE


def run():
    env = ClimbingEnv(str(ROOT / "urdf/real/scene.xml"))
    m, g = env.model, env.leg_guard
    limits = np.array([m.joint(name).range for name in JOINTS])
    lo, hi = limits.T.copy()
    zero = np.zeros(12)
    into = zero.copy()
    into[[1, 7]] = np.radians([-5, 5])
    ctrl = env.data.ctrl.copy()
    ctrl[g.indices] = into
    env.step(ctrl)
    assert np.allclose(env.data.ctrl[g.indices], guard_legs(np, zero, into))
    assert 0 < env.data.ctrl[g.indices[7]] < np.radians(2)
    assert pair_clearances(np, into).min() < 0
    rng = np.random.default_rng(17)
    visits = np.zeros((12, 2), bool)
    valid = 0
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "interlock.so"
        subprocess.run(["cc","-shared","-fPIC","-O2","-std=c99","-Wall","-Wextra","-Werror",
                        str(ROOT / "control/leg_interlock.c"),"-o",str(lib)],check=True)
        c = ctypes.CDLL(str(lib)).leg_interlock
        ptr = np.ctypeslib.ndpointer(np.float64, ndim=1, shape=(12,), flags="C_CONTIGUOUS")
        c.argtypes = [ptr]*5 + [ctypes.c_int,ptr]
        out = np.zeros(12)
        for _ in range(800):
            q, target = rng.uniform(lo, hi, (2,12))
            q = np.ascontiguousarray(q)
            gap = pair_clearances(np,q).min()
            if gap < CLEARANCE:
                assert not c(q,target,zero,lo,hi,1,out)
                continue
            valid += 1
            clipped = guard_legs(np,q,target)
            assert c(q,target,zero,lo,hi,1,out)
            assert np.allclose(clipped,out,atol=1e-12,rtol=0)
            for frac in (rng.random(12), np.ones(12)):
                assert pair_clearances(np,q+frac*(clipped-q)).min() >= CLEARANCE-1e-7
            for j,k in np.argwhere(~visits):
                edge=q.copy(); edge[j]=limits[j,k]
                if pair_clearances(np,edge).min() >= CLEARANCE+.001:
                    start=edge.copy(); start[j]+=(1 if k==0 else -1)*1e-6
                    visits[j,k]=np.allclose(edge,guard_legs(np,start,edge),atol=1e-12,rtol=0)
        assert not c(zero,into,zero,lo,hi,0,out) and not c(zero,into,np.ones(12),lo,hi,1,out)
        assert visits.all(),np.argwhere(~visits)
    print(f"800 pairs, {valid} clear starts, both endpoints for all 12 joints; "
          f"opposed 5-degree request becomes {np.degrees(abs(env.data.ctrl[g.indices[1]])):.3f} deg per hip.")
    check_standing_trajectory()
    import jax
    import jax.numpy as jp
    result = np.asarray(jax.jit(lambda a,b:guard_legs(jp,a,b))(jp.array(zero),jp.array(into)))
    assert np.allclose(result,guard_legs(np,zero,into),atol=1e-7)
    print("Compiled JAX vs native controller and CPU command path passed.")


if __name__=="__main__":
    run()
