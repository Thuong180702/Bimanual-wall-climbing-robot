"""CNC rules every milled part follows (2026-12-01 machinability pass).

An end mill leaves its own radius in every inside corner it cannot cut as a floor-wall edge: the corners of
windows, slots and pockets. blind_corners() finds the sharp inside edges no tool reaches that way (neither face's
normal is a clear approach). relieve() rounds them to R (the corner radius the 2D drawings call out)."""
import numpy as np
from cadgen import build123d as bd
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp_Face
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec

R = 3.0            # inside corner radius (6 mm end mill)


def _normal(face, p):
    pr = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(face))
    u, v = pr.LowerDistanceParameters()
    pt, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(u, v, pt, n)
    if n.Magnitude() < 1e-12:
        return None
    n.Normalize()
    return np.array([n.X(), n.Y(), n.Z()])


def blind_corners(shape):
    """[(edge, midpoint, length)] sharp inside edges that no end mill cuts as a floor-wall edge"""
    so = shape.wrapped
    cls = BRepClass3d_SolidClassifier(so)
    hit = IntCurvesFace_ShapeIntersector()
    hit.Load(so, 1e-6)

    def inside(q):
        cls.Perform(gp_Pnt(*q), 1e-7)
        return cls.State() == TopAbs_IN

    def escapes(q, d):
        hit.Perform(gp_Lin(gp_Pnt(*q), gp_Dir(*d)), 0.0, 1e5)
        return hit.NbPnt() == 0

    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(so, TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    for i in range(1, m.Extent() + 1):
        fl = list(m.FindFromIndex(i))
        if len(fl) != 2:
            continue
        e = TopoDS.Edge_s(m.FindKey(i))
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        n1, n2 = _normal(TopoDS.Face_s(fl[0]), p), _normal(TopoDS.Face_s(fl[1]), p)
        if n1 is None or n2 is None:
            continue
        d = n1 - n2
        if np.linalg.norm(d) < 0.05:                       # tangent: no corner
            continue
        P = np.array([p.X(), p.Y(), p.Z()])
        if not inside(P + 0.03 * d / np.linalg.norm(d)):   # convex
            continue
        b = n1 + n2
        q = P + 0.2 * b / max(np.linalg.norm(b), 1e-9)
        if escapes(q, n1) or escapes(q, n2):
            continue
        out.append((bd.Edge(e), P, bd.Edge(e).length))
    return out


def _at(shape, P, tol=1e-3):
    for e in shape.edges():
        d = np.array(tuple(e.position_at(0.5))) - P
        if d @ d < tol:
            return e
    return None


def relieve(shape, r=R, *, check_intersections=False):
    """shape with its blind inside corners rounded to r (all at once), else edge by edge with the largest of
    r, r/2, 1.5, 1 that the edge takes; returns (shape, [midpoints left sharp])"""
    bc = blind_corners(shape)
    if not bc:
        return shape, []
    def ok(t, s):
        return (t.is_valid and len(t.solids()) == len(s.solids())
                and (not check_intersections or BRepAlgoAPI_Check(t.wrapped).IsValid()))
    try:
        t = bd.fillet([e for e, _, _ in bc], r)
        if ok(t, shape):
            return t, []
    except Exception:
        pass
    s, left = shape, []
    for _, P, _ in bc:
        e = _at(s, P)
        if e is None:
            continue                                        # consumed by a neighbour's fillet
        for rr in (r, r / 2, 1.5, 1.0):
            try:
                t = bd.fillet([e], rr)
            except Exception:
                continue
            if ok(t, s):
                s = t
                break
        else:
            left.append(P)
    return s, left


def relieved(shape, r=R, *, check_intersections=False):
    """relieve() solid by solid, twice (a fillet can leave a new blind corner next to it); the shape only"""
    sols = shape.solids()
    if len(sols) > 1:
        return bd.Compound([relieved(s, r, check_intersections=check_intersections) for s in sols])
    s = shape
    for _ in range(2):
        s, left = relieve(s, r, check_intersections=check_intersections)
        if not left and not blind_corners(s):
            break
    return s


def machined(fn=None, *, check_intersections=False):
    """decorator for a made part's function: its result (a shape, or {name: shape}) with blind corners relieved,
    computed once per argument set"""
    import functools
    if fn is None:
        return functools.partial(machined, check_intersections=check_intersections)
    memo = {}

    @functools.wraps(fn)
    def wrap(*a):
        if a not in memo:
            out = fn(*a)
            memo[a] = ({k: relieved(v, check_intersections=check_intersections) for k, v in out.items()}
                       if isinstance(out, dict) else relieved(out, check_intersections=check_intersections))
        out = memo[a]
        return dict(out) if isinstance(out, dict) else out
    return wrap
