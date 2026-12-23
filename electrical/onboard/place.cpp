// Placer for place.py: simulated annealing over position, rotation and board side. Reads the problem on stdin, writes
// "ref x y rot(0-3) side overlap" lines, on a 0.1 mm grid so that fine-pitch pads sit on the router's. Cost: each bypass part's distance to its pins, net length, overlap.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
struct V { double x, y; };
struct R { double a, b, c, d; };                            // x0 y0 x1 y1
struct Pad { V o; int net; double th; };                    // th: half size of a through-hole pad with its clearance, 0 on SMD
struct Part { string ref; bool fixed; int sides; R box; vector<Pad> pad; V p; int rot, side; bool th; };
struct Near { int a, pa, b; vector<int> pb; double w; };    // pad pa of part a by the closest of pads pb of part b
static V turn(V o, int rot, int side) {                    // KiCad: y down, positive angles counter-clockwise; flip left-right
    for (int i = 0; i < rot; i++) o = {o.y, -o.x};
    return side ? V{-o.x, o.y} : o;
}
vector<Part> P; vector<Near> N; vector<pair<int, R>> keep; vector<vector<pair<int, int>>> net; vector<double> nw;
vector<vector<int>> partNets, partNears;
double W, H, EDGE, GAP;
static R place(const R &r, const Part &q) {
    V a = turn({r.a, r.b}, q.rot, q.side), b = turn({r.c, r.d}, q.rot, q.side);
    return {q.p.x + min(a.x, b.x), q.p.y + min(a.y, b.y), q.p.x + max(a.x, b.x), q.p.y + max(a.y, b.y)};
}
static V pad(int i, int k) { V o = turn(P[i].pad[k].o, P[i].rot, P[i].side); return {P[i].p.x + o.x, P[i].p.y + o.y}; }
static double over(const R &x, const R &y, double g) {      // overlap area plus depth, so thin overlaps still push
    double w = min(x.c, y.c) - max(x.a, y.a) + g, h = min(x.d, y.d) - max(x.b, y.b) + g;
    return w > 1e-6 && h > 1e-6 ? w * h + min(w, h) : 0;
}
static double overlap(int i) {
    const Part &q = P[i]; R b = place(q.box, q); double s = 0;
    if (!q.fixed) {
        s += 4 * (max(0., EDGE - b.a) + max(0., EDGE - b.b) + max(0., b.c - W + EDGE) + max(0., b.d - H + EDGE));
        for (auto &[m, k] : keep) if (m >> q.side & 1) s += over(b, k, 0);
    }
    for (int j = 0; j < (int)P.size(); j++) if (j != i && !(q.fixed && P[j].fixed)) {
        const Part &o = P[j];
        if (o.side == q.side) s += over(b, place(o.box, o), GAP);
        else {                                              // the leads of a through-hole part reach the other side
            if (o.th) for (int k = 0; k < (int)o.pad.size(); k++) if (o.pad[k].th) { V c = pad(j, k); double t = o.pad[k].th; s += over(b, {c.x - t, c.y - t, c.x + t, c.y + t}, 0); }
            if (q.th) for (int k = 0; k < (int)q.pad.size(); k++) if (q.pad[k].th) { V c = pad(i, k); double t = q.pad[k].th; s += over(place(o.box, o), {c.x - t, c.y - t, c.x + t, c.y + t}, 0); }
        }
    }
    return s;
}
static double nearCost(const Near &n) {
    V a = pad(n.a, n.pa); double d = 1e9;
    for (int k : n.pb) { V b = pad(n.b, k); d = min(d, hypot(a.x - b.x, a.y - b.y)); }
    if (P[n.a].side != P[n.b].side) d += 0.8;               // a via
    return n.w * (d + max(0., d - 2.5) * max(0., d - 2.5));
}
static double netCost(int n) {
    double a = 1e9, b = 1e9, c = -1e9, d = -1e9; int sides = 0;
    for (auto &[i, k] : net[n]) { V p = pad(i, k); a = min(a, p.x); c = max(c, p.x); b = min(b, p.y); d = max(d, p.y); sides |= 1 << P[i].side; }
    return net[n].size() < 2 ? 0 : nw[n] * (c - a + d - b + (sides == 3 ? 1.0 : 0));
}
static double local(int i) {
    double s = 0;
    for (int n : partNets[i]) s += netCost(n);
    for (int n : partNears[i]) s += nearCost(N[n]);
    return s;
}
int main(int argc, char **argv) {
    int seed = atoi(argv[1]); double moves = atof(argv[2]);
    int np, nn, nk, ne; cin >> W >> H >> EDGE >> GAP >> np >> nn >> ne >> nk;
    nw.resize(nn); for (auto &w : nw) cin >> w;
    P.resize(np); net.resize(nn); partNets.resize(np); partNears.resize(np);
    for (int i = 0; i < np; i++) {
        Part &q = P[i]; int m; cin >> q.ref >> q.fixed >> q.sides >> q.box.a >> q.box.b >> q.box.c >> q.box.d >> q.p.x >> q.p.y >> q.rot >> q.side >> m;
        q.pad.resize(m); q.th = false;
        for (int k = 0; k < m; k++) { auto &p = q.pad[k]; cin >> p.o.x >> p.o.y >> p.net >> p.th; q.th |= p.th > 0; if (p.net >= 0) net[p.net].push_back({i, k}), partNets[i].push_back(p.net); }
        sort(partNets[i].begin(), partNets[i].end()); partNets[i].erase(unique(partNets[i].begin(), partNets[i].end()), partNets[i].end());
    }
    N.resize(ne);
    for (int i = 0; i < ne; i++) { auto &n = N[i]; int m; cin >> n.a >> n.pa >> n.b >> n.w >> m; n.pb.resize(m); for (int &k : n.pb) cin >> k; partNears[n.a].push_back(i); if (n.b != n.a) partNears[n.b].push_back(i); }
    keep.resize(nk); for (auto &[m, k] : keep) cin >> m >> k.a >> k.b >> k.c >> k.d;   // m: 1 front, 2 back, 3 both
    mt19937 g(seed); auto u = [&] { return uniform_real_distribution<double>(0, 1)(g); };
    vector<int> mv; for (int i = 0; i < np; i++) if (!P[i].fixed) mv.push_back(i);
    for (int i : mv) if (seed) { P[i].p = {round(W * u() * 10) / 10, round(H * u() * 10) / 10}; if (P[i].sides == 3) P[i].side = u() < 0.5; else P[i].side = P[i].sides == 2; }
    auto rnd = [](double v) { return round(v * 10) / 10; };
    for (double it = 0; it < moves; it++) {
        double f = it / moves, T = 12 * pow(0.0015, f), lam = 1.5 * pow(200, f), r = max(0.15, 0.5 * max(W, H) * pow(1 - f, 1.5));
        int i = mv[(int)(u() * mv.size())], j = -1; double k = u();
        Part s = P[i], sj;
        if (k < 0.12) { j = mv[(int)(u() * mv.size())]; if (j == i) continue; sj = P[j]; }
        double c0 = local(i) + lam * overlap(i) + (j >= 0 ? local(j) + lam * overlap(j) : 0);
        if (j >= 0) { swap(P[i].p, P[j].p); if (P[i].side != P[j].side) { if (P[i].sides != 3 || P[j].sides != 3) { P[i] = s; P[j] = sj; continue; } swap(P[i].side, P[j].side); } }
        else if (k < 0.27) P[i].rot = (int)(u() * 4);
        else if (k < 0.37 && P[i].sides == 3) P[i].side ^= 1;
        else if (k < 0.45 && !partNears[i].empty()) {       // jump beside the pin it serves
            const Near &n = N[partNears[i][(int)(u() * partNears[i].size())]];
            if (n.a == i) { V b = pad(n.b, n.pb[0]); P[i].p = {rnd(b.x + 4 * (u() - 0.5)), rnd(b.y + 4 * (u() - 0.5))}; }
        } else P[i].p = {rnd(P[i].p.x + 2 * r * (u() - 0.5)), rnd(P[i].p.y + 2 * r * (u() - 0.5))};
        double c1 = local(i) + lam * overlap(i) + (j >= 0 ? local(j) + lam * overlap(j) : 0);
        if (c1 > c0 && u() > exp((c0 - c1) / T)) { P[i] = s; if (j >= 0) P[j] = sj; }
    }
    double c = 0, o = 0;
    for (int n = 0; n < nn; n++) c += netCost(n);
    for (auto &n : N) c += nearCost(n);
    for (int i : mv) o += overlap(i);
    printf("cost %.3f %.4f\n", c, o);
    for (int i : mv) printf("%s %.3f %.3f %d %d %.2f\n", P[i].ref.c_str(), P[i].p.x, P[i].p.y, P[i].rot, P[i].side, overlap(i));
}
