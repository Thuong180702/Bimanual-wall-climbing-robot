#include "leg_interlock.h"
#include "leg_geometry.h"
#include <math.h>

typedef struct { double low[N_PLANES], high[N_PLANES]; } Box;

static double dot(const double a[3], const double b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static void envelopes(const double q[6], int right, Box out[8]) {
    const int axis[6] = {2, 0, 1, 1, 1, 0};
    double rot[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    if (right) rot[1][1]=-1;
    double pos[3] = {0,0,0};
    for (int j=0; j<6; ++j) {
        int a = (axis[j]+1)%3, b = (axis[j]+2)%3;
        double angle = right && axis[j]!=1 ? -q[j] : q[j];
        double c=cos(angle), s=sin(angle);
        for (int i=0; i<3; ++i) {
            pos[i] += dot(rot[i], offsets[j]);
            double x=rot[i][a], y=rot[i][b];
            rot[i][a] = c*x + s*y;
            rot[i][b] = -s*x + c*y;
        }
        for (int i=0; i<N_PLANES; ++i) {
            double origin=dot(normals[i],pos), projection[3]={0};
            for (int k=0;k<3;++k)
                for (int d=0;d<3;++d)
                    projection[k]+=normals[i][d]*rot[d][k];
            double lo=origin,hi=origin;
            for (int k=0; k<3; ++k) {
                double u=projection[k]*boxes[j][0][k], v=projection[k]*boxes[j][1][k];
                lo += fmin(u,v);
                hi += fmax(u,v);
            }
            if (j<3) {
                lo=INFINITY;
                hi=-INFINITY;
                for (int v=0; v<counts[j]; ++v) {
                    double h=projection[0]*prisms[j][v][0]+projection[1]*prisms[j][v][1];
                    lo=fmin(lo,h);
                    hi=fmax(hi,h);
                }
                double z0=projection[2]*boxes[j][0][2], z1=projection[2]*boxes[j][1][2];
                lo+=origin+fmin(z0,z1);
                hi+=origin+fmax(z0,z1);
            }
            out[j].low[i]=lo;
            out[j].high[i]=hi;
            if (j==3 || j==5) {
                for (int r=0; r<2; ++r) {
                    Box *rod = &out[6+r];
                    double pin=origin+dot(projection,pins[r][j==5]);
                    if (j==3) {
                        double swing=crank_radius*hypot(projection[0],projection[2]);
                        rod->low[i]=pin-swing-rod_radius;
                        rod->high[i]=pin+swing+rod_radius;
                    } else {
                        rod->low[i]=fmin(rod->low[i],pin-rod_radius);
                        rod->high[i]=fmax(rod->high[i],pin+rod_radius);
                    }
                }
            }
        }
    }

}

int leg_interlock(const double measured[12], const double target[12],
                  const double error_rad[12], const double lower[12],
                  const double upper[12], int feedback_valid,
                  double accepted[12]) {
    if (!feedback_valid) return 0;
    Box box[2][8];
    double move[2][8]={{0}}, uncertainty[2][8]={{0}};
    for (int j=0; j<12; ++j) {
        if (!isfinite(measured[j]) || !isfinite(target[j]) || !isfinite(error_rad[j])
            || !isfinite(lower[j]) || !isfinite(upper[j]) || lower[j]>=upper[j]
            || error_rad[j]<0 || measured[j]<lower[j] || measured[j]>upper[j]
            || target[j]<lower[j] || target[j]>upper[j]) return 0;
        for (int i=0; i<8; ++i) {
            move[j/6][i] += lever[i][j%6]*fabs(target[j]-measured[j]);
            uncertainty[j/6][i] += lever[i][j%6]*error_rad[j];
        }
    }
    envelopes(measured,0,box[0]);
    envelopes(measured+6,1,box[1]);
    double fraction=1;
    for (int l=0; l<8; ++l) for (int r=0; r<8; ++r) {
        double gap=-INFINITY;
        for (int k=0; k<N_PLANES; ++k) {
            gap=fmax(gap, box[0][l].low[k]-box[1][r].high[k]);
            gap=fmax(gap, box[1][r].low[k]-box[0][l].high[k]);
        }
        double room=gap-clearance-uncertainty[0][l]-uncertainty[1][r];
        if (room<0) return 0;
        double travel=move[0][l]+move[1][r];
        if (travel>0) fraction=fmin(fraction,room/travel);
    }
    for (int j=0; j<12; ++j)
        accepted[j]=measured[j]+fraction*(target[j]-measured[j]);
    return 1;
}
