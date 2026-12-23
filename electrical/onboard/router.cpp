// Grid router for route.py: negotiated congestion (PathFinder) with A*, 45-degree moves, any number of layers.
// Reads the board on stdin (see route.py), writes "T net layer x0 y0 x1 y1" / "V net x y" / "F net pin" lines (mm).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <queue>
#include <string>
#include <vector>
using namespace std;
struct P { double x, y; };
using Poly = vector<P>;
struct Class { double w, clr, via, drill; };
struct Net { int cls; bool plane; vector<vector<pair<int, Poly>>> pins; };   // a pin: its copper, layer by layer
double G, W, H, EDGE;
int NX, NY, NL, NC, XY;
vector<Class> C;
vector<Net> N;
vector<int> routable, planeLayer;
static double seg(P p, P a, P b) {
    double dx = b.x - a.x, dy = b.y - a.y, l = dx * dx + dy * dy;
    double t = l > 0 ? max(0., min(1., ((p.x - a.x) * dx + (p.y - a.y) * dy) / l)) : 0;
    return hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}
static bool in(P p, const Poly &q) {
    bool r = false;
    for (size_t i = 0, j = q.size() - 1; i < q.size(); j = i++)
        if ((q[i].y > p.y) != (q[j].y > p.y) && p.x < (q[j].x - q[i].x) * (p.y - q[i].y) / (q[j].y - q[i].y) + q[i].x) r = !r;
    return r;
}
static double edgeDist(P p, const Poly &q) {
    double d = 1e9;
    for (size_t i = 0, j = q.size() - 1; i < q.size(); j = i++) d = min(d, seg(p, q[j], q[i]));
    return d;
}
template <class F> void near(const Poly &q, double r, F f) {   // nodes within r of the polygon
    double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (auto &p : q) x0 = min(x0, p.x), y0 = min(y0, p.y), x1 = max(x1, p.x), y1 = max(y1, p.y);
    for (int j = max(0, (int)ceil((y0 - r) / G)); j <= min(NY - 1, (int)floor((y1 + r) / G)); j++)
        for (int i = max(0, (int)ceil((x0 - r) / G)); i <= min(NX - 1, (int)floor((x1 + r) / G)); i++) {
            P p{i * G, j * G};
            if (in(p, q) || (r > 0 && edgeDist(p, q) < r)) f(j * NX + i);
        }
}
Poly readPoly() {
    int n; cin >> n; Poly q(n);
    for (auto &p : q) cin >> p.x >> p.y;
    return q;
}
const int FREE = -1, WALL = -2;
static void claim(int &o, int net) { if (o == FREE) o = net; else if (o != net) o = WALL; }
int main() {
    int iters; double viaCost;
    cin >> G >> W >> H >> EDGE >> NL >> NC >> viaCost >> iters;
    NX = (int)floor(W / G) + 1; NY = (int)floor(H / G) + 1; XY = NX * NY;
    C.resize(NC); for (auto &c : C) cin >> c.w >> c.clr >> c.via >> c.drill;
    routable.resize(NL); for (auto &r : routable) cin >> r;
    vector<vector<int>> own(NC, vector<int>(XY * NL, FREE)), ownV(NC, vector<int>(XY, FREE));
    vector<vector<char>> planeOK;   // per net: where a via lands in its plane
    int nn; cin >> nn; N.resize(nn); planeOK.resize(nn);
    for (auto &n : N) cin >> n.cls;
    for (int c = 0; c < NC; c++)                               // the board edge
        for (int k = 0; k < XY; k++) {
            double x = (k % NX) * G, y = (k / NX) * G, d = min(min(x, W - x), min(y, H - y));
            if (d < EDGE + C[c].w / 2) for (int l = 0; l < NL; l++) own[c][l * XY + k] = WALL;
            if (d < EDGE + C[c].via / 2) ownV[c][k] = WALL;
        }
    const double M = 0.004;
    string t;
    while (cin >> t && t != "END") {
        if (t == "C") {                                        // copper: net layer viaInPad poly
            int net, l, vip; cin >> net >> l >> vip; Poly q = readPoly();
            for (int c = 0; c < NC; c++) {
                double clr = max(C[c].clr, net >= 0 ? C[N[net].cls].clr : 0.) + M;
                near(q, C[c].w / 2 + clr, [&](int k) { claim(own[c][l * XY + k], net < 0 ? WALL : net); });
                near(q, C[c].via / 2 + clr, [&](int k) { claim(ownV[c][k], net < 0 ? WALL : net); });
                if (!vip) near(q, C[c].via / 2, [&](int k) { ownV[c][k] = WALL; });
            }
        } else if (t == "H") {                                 // a hole: x y drill
            double x, y, d; cin >> x >> y >> d; Poly q{{x, y}, {x, y}};
            for (int c = 0; c < NC; c++) near(q, d / 2 + 0.25 + C[c].drill / 2 + M, [&](int k) { ownV[c][k] = WALL; });
        } else if (t == "K") {                                 // no tracks: layer poly
            int l; cin >> l; Poly q = readPoly();
            for (int c = 0; c < NC; c++) near(q, C[c].w / 2 + 0.03, [&](int k) { own[c][l * XY + k] = WALL; });
        } else if (t == "KV") {                                // no vias: poly
            Poly q = readPoly();
            for (int c = 0; c < NC; c++) near(q, C[c].via / 2, [&](int k) { ownV[c][k] = WALL; });
        } else if (t == "Z") {                                 // a plane: net poly
            int net; cin >> net; Poly q = readPoly(); N[net].plane = true;
            if (planeOK[net].empty()) planeOK[net].assign(XY, 0);
            double r = C[N[net].cls].via / 2;
            near(q, 0, [&](int k) { if (edgeDist({(k % NX) * G, (k / NX) * G}, q) > r) planeOK[net][k] = 1; });
        } else if (t == "P") {                                 // a pin: net n (layer poly)*n
            int net, m; cin >> net >> m; vector<pair<int, Poly>> v;
            while (m--) { int l; cin >> l; v.push_back({l, readPoly()}); }
            N[net].pins.push_back(v);
        }
    }
    vector<vector<uint8_t>> occ(NC, vector<uint8_t>(XY * NL, 0)), occV(NC, vector<uint8_t>(XY, 0));
    vector<vector<float>> hist(1, vector<float>(XY * NL, 0)); vector<float> histV(XY, 0);
    struct Route { vector<vector<int>> paths; vector<pair<int, int>> touched, touchedV; vector<int> vias, fail; };
    vector<Route> R(nn);
    vector<vector<vector<vector<int>>>> pinNodes(nn);
    for (int n = 0; n < nn; n++)
        for (auto &pin : N[n].pins) {
            vector<vector<int>> v(1);
            for (auto &[l, q] : pin) near(q, 0, [&, l = l](int k) {
                if (int o = own[N[n].cls][l * XY + k]; o == FREE || o == n) v[0].push_back(l * XY + k); });
            pinNodes[n].push_back(v);
        }
    auto disk = [&](int k, double r, auto f) {
        int m = (int)floor(r / G + 1e-6), x = k % NX, y = k / NX;
        for (int j = max(-m, -y); j <= min(m, NY - 1 - y); j++)
            for (int i = max(-m, -x); i <= min(m, NX - 1 - x); i++)
                if ((i * i + j * j) * G * G < r * r - 1e-6) f(k + j * NX + i);
    };
    vector<int> stamp(XY * NL, 0), stampV(XY, 0); int tick = 0;
    auto rip = [&](int n) {
        for (auto [c, k] : R[n].touched) occ[c][k]--;
        for (auto [c, k] : R[n].touchedV) occV[c][k]--;
        R[n] = Route();
    };
    auto lay = [&](int n) {
        Class &a = C[N[n].cls];
        for (int c = 0; c < NC; c++) {
            double clr = max(a.clr, C[c].clr); tick++;
            auto tr = [&](int k) { if (stamp[k] != tick) stamp[k] = tick, occ[c][k]++, R[n].touched.push_back({c, k}); };
            auto vi = [&](int k) { if (stampV[k] != tick) stampV[k] = tick, occV[c][k]++, R[n].touchedV.push_back({c, k}); };
            for (auto &p : R[n].paths) for (int k : p) {
                int l = k / XY; disk(k % XY, a.w / 2 + clr + C[c].w / 2, [&](int q) { tr(l * XY + q); });
                disk(k % XY, a.w / 2 + clr + C[c].via / 2, vi);
            }
            for (int k : R[n].vias) {
                disk(k, a.via / 2 + clr + C[c].w / 2, [&](int q) { for (int l = 0; l < NL; l++) tr(l * XY + q); });
                disk(k, a.via / 2 + clr + C[c].via / 2, vi);
            }
        }
    };
    vector<float> g(XY * NL, 1e18f); vector<int> from(XY * NL, -1); vector<char> goal(XY * NL, 0), tree(XY * NL, 0);
    const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    double pres = 0.5;
    auto route = [&](int n, bool strict) {
        int c = N[n].cls; vector<int> &o = own[c], &ov = ownV[c];
        vector<int> treeList, seen; int np = N[n].pins.size();
        auto addTree = [&](int k) { if (!tree[k]) tree[k] = 1, treeList.push_back(k); };
        auto box = [&](int p) {
            array<int, 4> b{1 << 30, 1 << 30, -1, -1};
            for (int k : pinNodes[n][p][0]) { int x = k % XY % NX, y = k % XY / NX; b = {min(b[0], x), min(b[1], y), max(b[2], x), max(b[3], y)}; }
            return b; };
        vector<char> done(np, 0); vector<array<int, 4>> bx; for (int p = 0; p < np; p++) bx.push_back(box(p));
        auto search = [&](const vector<int> &src, const array<int, 4> *b, bool plane) {
            using Q = pair<float, int>; priority_queue<Q, vector<Q>, greater<Q>> q;
            auto h = [&](int k) -> float {
                if (!b) return 0; int x = k % XY % NX, y = k % XY / NX;
                int dx = max(0, max((*b)[0] - x, x - (*b)[2])), dy = max(0, max((*b)[1] - y, y - (*b)[3]));
                return max(dx, dy) + 0.414f * min(dx, dy); };
            auto push = [&](int k, float d, int f) { if (d < g[k]) { if (g[k] > 1e17f) seen.push_back(k); g[k] = d; from[k] = f; q.push({d + h(k), k}); } };
            for (int k : src) push(k, 0, -1);
            int end = -1; bool viaEnd = false; float best = 1e18f; int bestK = -1;
            while (!q.empty()) {
                auto [f, k] = q.top(); q.pop();
                if (f >= best) { end = bestK; viaEnd = true; break; }
                if (f > g[k] + h(k) + 1e-3f) continue;
                if (goal[k]) { end = k; break; }
                int l = k / XY, xy = k % XY, x = xy % NX, y = xy / NX;
                auto cell = [&](int k2) -> float {
                    if (o[k2] != FREE && o[k2] != n) return -1; int oc = occ[c][k2];
                    if (strict && oc) return -1; return (1 + hist[0][k2]) * (1 + pres * oc); };
                auto viaAt = [&]() -> float {
                    if (ov[xy] != FREE && ov[xy] != n) return -1; int oc = occV[c][xy];
                    if (strict && oc) return -1;
                    for (int v : R[n].vias) if (hypot(v % NX - x, v / NX - y) * G < C[c].drill + 0.25 + M) return -1;
                    return viaCost / G * (1 + histV[xy]) * (1 + pres * oc); };
                float v = viaAt();
                if (v >= 0) {
                    if (plane && planeOK[n][xy] && g[k] + v * 0.5f < best) best = g[k] + v * 0.5f, bestK = k;
                    for (int l2 = 0; l2 < NL; l2++) if (l2 != l && routable[l2])
                        if (float s = cell(l2 * XY + xy); s >= 0) push(l2 * XY + xy, g[k] + v, k);
                }
                if (routable[l]) for (int d = 0; d < 8; d++) {
                    int x2 = x + DX[d], y2 = y + DY[d]; if (x2 < 0 || y2 < 0 || x2 >= NX || y2 >= NY) continue;
                    int k2 = l * XY + y2 * NX + x2; float s = cell(k2); if (s < 0) continue;
                    if (from[k] >= 0 && from[k] / XY == l) { int back = k - from[k]; if (back != k2 - k) s += 0.3f; }
                    push(k2, g[k] + s * (d < 4 ? 1.f : 1.4142f), k);
                }
            }
            if (end < 0 && best < 1e17f) end = bestK, viaEnd = true;
            if (end >= 0) {
                vector<int> p; int k = end; if (viaEnd) R[n].vias.push_back(k % XY);
                while (k >= 0) {
                    if (!p.empty() && p.back() / XY != k / XY) { R[n].vias.push_back(k % XY); R[n].paths.push_back(p); p.clear(); }
                    p.push_back(k); addTree(k); k = from[k]; }
                R[n].paths.push_back(p);
            }
            for (int k : seen) g[k] = 1e18f, from[k] = -1; seen.clear();
            return end >= 0; };
        if (N[n].plane) {
            for (int p = 0; p < np; p++) {
                for (int k : treeList) goal[k] = 1;            // a routed neighbour with its via will do too
                if (pinNodes[n][p][0].empty() || !search(pinNodes[n][p][0], nullptr, true)) R[n].fail.push_back(p);
                else for (int k : pinNodes[n][p][0]) addTree(k);
                for (int k : treeList) goal[k] = 0; }
        } else if (np) {
            done[0] = 1; for (int k : pinNodes[n][0][0]) addTree(k);
            vector<int> dist(np, 1 << 30); int last = 0;
            for (int m = 1; m < np; m++) {
                int best = -1;
                for (int p = 0; p < np; p++) if (!done[p]) {
                    int dx = max({0, bx[last][0] - bx[p][2], bx[p][0] - bx[last][2]}), dy = max({0, bx[last][1] - bx[p][3], bx[p][1] - bx[last][3]});
                    dist[p] = min(dist[p], dx + dy); if (best < 0 || dist[p] < dist[best]) best = p; }
                done[best] = 1; last = best;
                for (int k : pinNodes[n][best][0]) goal[k] = 1;
                if (pinNodes[n][best][0].empty() || !search(treeList, &bx[best], false)) R[n].fail.push_back(best);
                else for (int k : pinNodes[n][best][0]) addTree(k);
                for (int k : pinNodes[n][best][0]) goal[k] = 0; }
        }
        for (int k : treeList) tree[k] = 0; };
    vector<int> order(nn); for (int i = 0; i < nn; i++) order[i] = i;
    auto span = [&](int n) { double a = 1e9, b = 1e9, c = -1e9, d = -1e9; for (auto &p : N[n].pins) for (auto &[l, q] : p) for (auto &s : q) a = min(a, s.x), b = min(b, s.y), c = max(c, s.x), d = max(d, s.y); return c - a + d - b; };
    vector<double> sp(nn); for (int i = 0; i < nn; i++) sp[i] = N[i].plane ? 1e6 : span(i);
    sort(order.begin(), order.end(), [&](int a, int b) { return sp[a] < sp[b]; });
    auto clash = [&](int n) {
        int c = N[n].cls, bad = 0;
        for (auto &p : R[n].paths) for (int k : p) if (occ[c][k] > 1) bad++, hist[0][k] += 0.5;
        for (int k : R[n].vias) if (occV[c][k] > 1) bad++, histV[k] += 0.5;
        return bad; };
    vector<char> redo(nn, 1);
    for (int it = 0; it < iters; it++) {
        for (int n : order) if (redo[n]) { rip(n); route(n, false); lay(n); }
        int bad = 0, nets = 0, fail = 0;
        for (int n = 0; n < nn; n++) { int b = clash(n); redo[n] = b > 0; bad += b; nets += b > 0; fail += R[n].fail.size(); }
        fprintf(stderr, "%d/%d ", nets, fail);
        if (!bad) break; pres = min(pres * 1.5, 1e4); }
    for (int n : order) if (redo[n]) { rip(n); }                 // what is left: only where it fits
    for (int n : order) if (redo[n]) { route(n, true); lay(n); }
    int fails = 0;
    for (int n = 0; n < nn; n++) {
        for (auto &p : R[n].paths) for (size_t i = 0; i + 1 < p.size();) {
            size_t j = i + 1; while (j + 1 < p.size() && p[j + 1] - p[j] == p[i + 1] - p[i]) j++;
            int a = p[i] % XY, b = p[j] % XY;
            printf("T %d %d %.4f %.4f %.4f %.4f\n", n, p[i] / XY, a % NX * G, a / NX * G, b % NX * G, b / NX * G); i = j; }
        vector<int> v = R[n].vias; sort(v.begin(), v.end()); v.erase(unique(v.begin(), v.end()), v.end());
        for (int k : v) printf("V %d %.4f %.4f\n", n, k % NX * G, k / NX * G);
        for (int p : R[n].fail) printf("F %d %d\n", n, p), fails++; }
    fprintf(stderr, "(nets in conflict / pins unreachable, pass by pass)\n");
    return 0;
}
