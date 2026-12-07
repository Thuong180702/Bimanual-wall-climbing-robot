"""CNC machinability scan of every quote STEP: validity, sharp inner corners no end mill can reach,
small concave radii, thin walls, deep small holes, sliver faces -> dfm.json + text"""
import glob, json, math, os, sys
import numpy as np
from build123d import import_step
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_IN
from OCP.gp import gp_Pnt, gp_Lin, gp_Dir
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp_Face
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Vec
from OCP.BRepAdaptor import BRepAdaptor_Curve
import trimesh

Q = "/Users/admin/MyProject/Bimanual-wall-climbing-robot/cad/STEP/real/quote"
OUT = os.path.dirname(os.path.abspath(__file__))
THIN = 1.5          # mm, thinnest wall a shop mills in 7075 without chatter / breakthrough
RMIN = 1.0          # mm, smallest concave radius (2 mm end mill)


def normal(face, p):
    surf = BRep_Tool.Surface_s(face)
    pr = GeomAPI_ProjectPointOnSurf(p, surf)
    u, v = pr.LowerDistanceParameters()
    g = BRepGProp_Face(face)
    pt, n = gp_Pnt(), gp_Vec()
    g.Normal(u, v, pt, n)
    if n.Magnitude() < 1e-12:
        return None
    n.Normalize()
    return np.array([n.X(), n.Y(), n.Z()])


def scan(path):
    shp = import_step(path)
    so = shp.wrapped
    sols = shp.solids()
    r = dict(valid=bool(shp.is_valid), solids=len(sols), faces=len(shp.faces()))
    cls = BRepClass3d_SolidClassifier(so)
    inter = IntCurvesFace_ShapeIntersector()
    inter.Load(so, 1e-6)

    def inside(q):
        cls.Perform(gp_Pnt(*q), 1e-7)
        return cls.State() == TopAbs_IN

    def escapes(q, d):
        inter.Perform(gp_Lin(gp_Pnt(*q), gp_Dir(*d)), 0.0, 1e5)
        return inter.NbPnt() == 0

    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(so, TopAbs_EDGE, TopAbs_FACE, m)
    bad, nconc = [], 0
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        fl = list(m.FindFromIndex(i))
        if len(fl) != 2:
            continue
        c = BRepAdaptor_Curve(e)
        t = 0.5 * (c.FirstParameter() + c.LastParameter())
        p = c.Value(t)
        L = c.FirstParameter() - c.LastParameter()
        f1, f2 = TopoDS.Face_s(fl[0]), TopoDS.Face_s(fl[1])
        n1, n2 = normal(f1, p), normal(f2, p)
        if n1 is None or n2 is None:
            continue
        d = n1 - n2
        if np.linalg.norm(d) < 0.05:                  # tangent (fillet run-out): not a corner
            continue
        P = np.array([p.X(), p.Y(), p.Z()])
        if not inside(P + 0.03 * d / np.linalg.norm(d)):
            continue                                   # convex edge
        nconc += 1
        b = n1 + n2
        q = P + 0.2 * b / max(np.linalg.norm(b), 1e-9)
        # an end mill cuts a sharp concave edge only as a floor/wall edge: the tool comes in along one face's normal
        if escapes(q, n1) or escapes(q, n2):
            continue
        bad.append([round(x, 1) for x in P])
    r["concave"] = nconc
    r["sharp_unreachable"] = bad

    from OCP.BRepAdaptor import BRepAdaptor_Surface
    small, deep = [], []
    for f in shp.faces():
        gt = f.geom_type.name
        if gt not in ("CYLINDER", "TORUS"):
            continue
        ad = BRepAdaptor_Surface(f.wrapped)
        c = f.center()
        pc = np.array([c.X, c.Y, c.Z])
        n = normal(f.wrapped, gp_Pnt(*pc))
        if n is None:
            continue
        if gt == "CYLINDER":
            cy = ad.Cylinder()
            rad = cy.Radius()
            ax = cy.Axis()
            o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
            dv = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
            cc = o + dv * ((pc - o) @ dv)
        else:
            to = ad.Torus()
            rad = to.MinorRadius()
            ax = to.Axis()
            o = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()])
            dv = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
            rv = (pc - o) - dv * ((pc - o) @ dv)
            cc = o + rv / max(np.linalg.norm(rv), 1e-9) * to.MajorRadius()
        concave = (cc - pc) @ n > 0
        if not concave:
            continue
        if rad < RMIN - 1e-6:
            small.append((gt, round(rad, 2), [round(x, 1) for x in pc]))
        if gt == "CYLINDER" and rad <= 3.1:
            bb = f.bounding_box()
            corners = np.array([[x, y, z] for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for z in (bb.min.Z, bb.max.Z)])
            depth = float(np.ptp(corners @ dv))
            if depth / (2 * rad) > 8:
                deep.append((round(2 * rad, 1), round(depth, 1), [round(x, 1) for x in pc]))
    r["small_radius"] = small[:20]
    r["n_small_radius"] = len(small)
    r["deep_small_holes"] = deep

    tiny = [round(f.area, 3) for f in shp.faces() if f.area < 0.3]
    r["sliver_faces"] = tiny

    # wall thickness: rays inward from points sampled on every face (OCC outward normals)
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_OUT
    rng = np.random.default_rng(0)
    tot = sum(f.area for f in shp.faces())
    pts, th = [], []
    for f in shp.faces():
        fw = f.wrapped
        u0, u1, v0, v1 = BRepTools.UVBounds_s(fw)
        fc = BRepTopAdaptor_FClass2d(fw, 1e-6)
        g = BRepGProp_Face(fw)
        want = max(3, int(3000 * f.area / tot))
        got, tries = 0, 0
        while got < want and tries < want * 20:
            tries += 1
            u, v = rng.uniform(u0, u1), rng.uniform(v0, v1)
            if fc.Perform(gp_Pnt2d(u, v)) == TopAbs_OUT:
                continue
            pt, nv = gp_Pnt(), gp_Vec()
            g.Normal(u, v, pt, nv)
            if nv.Magnitude() < 1e-12:
                continue
            nv.Normalize()
            n = np.array([nv.X(), nv.Y(), nv.Z()])
            P = np.array([pt.X(), pt.Y(), pt.Z()])
            o = P - 0.01 * n
            inter.Perform(gp_Lin(gp_Pnt(*o), gp_Dir(*(-n))), 0.02, 1e5)
            t = min((inter.WParameter(i) for i in range(1, inter.NbPnt() + 1)), default=np.inf) + 0.01
            pts.append(P); th.append(t); got += 1
    th = np.array(th); pts = np.array(pts)
    w = th < THIN
    r["thin_min"] = round(float(th[np.isfinite(th)].min()), 2)
    r["thin_frac"] = round(float(w.mean()), 4)
    r["thin_at"] = [[round(x, 1) for x in pts[j]] + [round(float(th[j]), 2)] for j in np.argsort(th)[:8] if th[j] < THIN]
    return r


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(Q, "*.step")))
    if len(sys.argv) > 1:
        files = [f for f in files if any(a in os.path.basename(f) for a in sys.argv[1:])]
    res = {}
    for f in files:
        n = os.path.basename(f)[:-5]
        try:
            r = scan(f)
        except Exception as ex:
            r = dict(error=repr(ex))
        res[n] = r
        print("%-24s valid %s sol %s conc %4s sharp-unreach %3d smallR %3d deep %2d sliver %2d thin min %s frac %s" % (
            n, r.get("valid"), r.get("solids"), r.get("concave"), len(r.get("sharp_unreachable", [])),
            r.get("n_small_radius", 0), len(r.get("deep_small_holes", [])), len(r.get("sliver_faces", [])),
            r.get("thin_min"), r.get("thin_frac")), flush=True)
        json.dump(res, open(os.path.join(OUT, "dfm.json"), "w"), indent=1)
