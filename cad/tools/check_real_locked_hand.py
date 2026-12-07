"""Coupled finger drive, two cheek, and heel loads into the wrist bearing."""
from math import radians, sin, cos
import sys
import ngsolve as ng
import numpy as np
from netgen.occ import OCCGeometry
from pyngcore import SetNumThreads
from real_convergence import solve

SetNumThreads(2)
def region(axis, centre, inner, outer, low, high):
    return dict(axis=axis, centre=centre, inner=inner, outer=outer, low=low, high=high)
def force(reg, f, m=(0,0,0)):
    return dict(regions=[reg],force=f,moment=m)
fixed = region(0,[0,207,-29],20,25.5,35,48)
pin = [-30,0,-54]
heel = region(0,[-33.5,227.5,-41],0,12.5,-33.501,-33.499)
motor = region(1,[0,195,-97],30,39.5,194.999,195.001)
# Mean force on each cheek. Radial annular patches approximate bearing contact.
cheeks = [region(1,pin,5.7,6.3,206,214),region(1,pin,5.7,6.3,240.5,249.5)]
normal=np.array([.72960717,0,.68386649])
tooth=4658.894*normal
heel_reaction=6708.3
cheek_reaction=(tooth+np.array([heel_reaction,0,0]))/2
for h in map(float,sys.argv[2:]):
    mesh=ng.Mesh(OCCGeometry(sys.argv[1]).GenerateMesh(maxh=h,curvaturesafety=1,optsteps3d=2))
    for angle in ([-50] if h < 3 else [-50,5]):
        a=radians(angle+.25)
        rung=3531.6*np.array([sin(a),0,cos(a)])
        for pad_y in ((192,) if h < 3 else (192,222)):
            moment=np.cross([0,pad_y-195,0],rung)-np.cross([0,227.5-195,0],tooth)
            loads=[force(heel,[-heel_reaction,0,0]),force(motor,rung-tooth,moment),
                   *[force(ck,cheek_reaction) for ck in cheeks]]
            print(h,angle,pad_y,solve(mesh,dict(fixed=[fixed],loads=loads)),flush=True)
