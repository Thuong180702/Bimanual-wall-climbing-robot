"""Test the revised rear hardware against arm solids at selected poses (mm)."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from real import arm as A, harness as H, torso as T
from cadgen import build123d as bd

def main():
    parts = A.arm_parts()
    fixed = {k:v for k,v in T.chest_parts().items() if k.startswith(("anchor ", "power "))}
    fixed.update({n:bd.Pos(*c)*bd.Box(*s) for n,(c,s,_) in T.bay().items() if n in T.EXTERNAL_BAY})
    # New integral ears only, remove the unchanged portion inside the chest.
    for name,p in T.chest_parts().items():
        if name.startswith("side frame"):
            ax, az = T.ANCHOR                       # the ears, behind the back plate (x < -95)
            fixed[name] = p & (bd.Pos((ax - 20 - 95) / 2, 0, az) * bd.Box(-95 - (ax - 20), 200, 100))
    poses = dict(H.ARM_POSES)
    for flex in range(-170,61,10):
        for abd in (-12,8):
            poses[f"flex {flex} abd {abd}"]=(flex,abd,0,-20,0,0,0,-30)
    hits=[]
    for side in ("L","R"):
        obstacles = fixed if side=="L" else {n:bd.mirror(p,bd.Plane.XZ) for n,p in fixed.items()}
        boxes = {n:s.bounding_box() for n,s in obstacles.items()}
        for tag,q in poses.items():
            for i,arm in enumerate(A.pose(parts,*q)):
                box = arm.bounding_box()
                for n,shape in obstacles.items():
                    other = boxes[n]
                    if all(a<=d and c<=b for a,b,c,d in zip(box.min,box.max,other.min,other.max)):
                        vol=getattr(arm & shape,"volume",0)
                        if vol>.1:
                            hits.append((side,tag,i,n,round(vol,2)))
        print(side, len(poses), "poses",flush=True)
    print("intersections",hits,flush=True)
    if hits: raise SystemExit(1)
if __name__=="__main__":main()
