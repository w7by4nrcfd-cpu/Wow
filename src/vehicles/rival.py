"""Rival spacecraft (competitor). ~5 m long, faces +Z, centred at the origin. Original design, no logos or text."""
import os, hashlib, functools, numpy as np, manifold3d as mf
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from ..core import geo as g
from ..core.geo import Mesh, join, T, R, S, norm, box, cyl, lathe, tube, loft, extrude, rrect, torus, sphere, coil, fbm
from ..rendering import render as _render          # selects the Mitsuba variant
from ..rendering.materials import Mat, micro, worn, srgb

# ------------------------------------------------------------------ surface toolkit
def keyed(zk, v, z, sig=.09):
    """Fair curve through keys: PCHIP then Gaussian smoothing (C-inf, so reflections flow without kinks)."""
    o = np.argsort(zk); zk = np.asarray(zk, float)[o]; v = np.asarray(v, float)[o]; n = 1600; pad = 4 * sig
    x = np.linspace(zk[0] - pad, zk[-1] + pad, n); f = PchipInterpolator(zk, v); y = f(np.clip(x, zk[0], zk[-1])); d0, d1 = f(zk[0], 1), f(zk[-1], 1)
    y = y + np.minimum(x - zk[0], 0) * d0 + np.maximum(x - zk[-1], 0) * d1
    return np.interp(z, x, gaussian_filter1d(y, sig / (x[1] - x[0]), mode='nearest'))

def poly_ring(C, rad, bulge, seg, nf=7):
    """C (k,n,2) closed control polygons -> (k,m,2) rings: crowned edges (sagitta `bulge`, outward +) joined by tangent-continuous fillets of size `rad`."""
    C = np.asarray(C, float); k, n = C.shape[:2]; rad = np.broadcast_to(np.asarray(rad, float), (k, n)); bulge = np.broadcast_to(np.asarray(bulge, float), (k, n))
    e = np.roll(C, -1, 1) - C; L = np.linalg.norm(e, axis=2); d = e / np.maximum(L, 1e-9)[..., None]
    a = 0.5 * (C[..., 0] * np.roll(C[..., 1], -1, 1) - np.roll(C[..., 0], -1, 1) * C[..., 1]).sum(1); sg = np.sign(a)[:, None]
    nn = np.stack([d[..., 1], -d[..., 0]], -1) * sg[..., None]
    r = np.minimum(rad, .46 * np.minimum(L, np.roll(L, 1, 1))); r1 = np.roll(r, -1, 1); Sx = C + d * r[..., None]; Ex = np.roll(C, -1, 1) - d * r1[..., None]; Lt = np.maximum(L - r - r1, 1e-9); bulge = bulge * (Lt / np.maximum(L, 1e-9)) ** 2
    h = 4 * bulge / Lt; t0 = norm(d + nn * h[..., None]); t1 = norm(d - nn * h[..., None]); out = []
    seg = [seg] * n if np.isscalar(seg) else seg
    for i in range(n):
        s = np.linspace(0, 1, seg[i])[None, :, None]; out.append(Sx[:, i, None] * (1 - s) + Ex[:, i, None] * s + nn[:, i, None] * (bulge[:, i, None, None] * 4 * s * (1 - s)))
        j = (i + 1) % n; p0 = Ex[:, i, None]; p3 = Sx[:, j, None]; H = np.linalg.norm(p3 - p0, axis=2, keepdims=True) * .39; p1 = p0 + t1[:, i, None] * H; p2 = p3 - t0[:, j, None] * H
        s = np.linspace(0, 1, nf + 2)[None, 1:-1, None]; out.append(p0 * (1 - s) ** 3 + 3 * p1 * s * (1 - s) ** 2 + 3 * p2 * s * s * (1 - s) + p3 * s ** 3)
    return np.concatenate(out, 1)

class Skin:
    """Lofted closed surface P (k,m,3) with a (u,v) chart, exact normals, projection helpers and boolean carving that keeps shading and UVs."""
    def __init__(s, P, cap0=True, cap1=True, seg=None, nf=9):
        P = np.asarray(P, float); k, m = P.shape[:2]; V = P.reshape(-1, 3); F = g.grid_faces(k, m, False, True); v = V[F]; vol = np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()
        s.flip = vol < 0; s.seg, s.nf = seg, nf
        if vol < 0: P = P[:, ::-1]; V = P.reshape(-1, 3)
        s.P = P; s.k, s.m = k, m; v = V[F]; fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); N = np.zeros_like(V)
        for c in range(3): np.add.at(N, F[:, c], fn)
        s.N = norm(N).reshape(k, m, 3); s.wav = np.stack([fbm(V, 6.5, 2, seed=40 + c) for c in range(3)], -1).reshape(k, m, 3) * .016 + np.stack([fbm(V, 21., 2, seed=50 + c) for c in range(3)], -1).reshape(k, m, 3) * .007
        du = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; s.lu = du[-1]; s.u = du / du[-1]
        dv = np.linalg.norm(np.roll(P, -1, 1) - P, axis=2).mean(0); s.v = np.r_[0, np.cumsum(dv)] / dv.sum(); s.lv = dv.sum(); s.cap0, s.cap1 = cap0, cap1; s.marks = []
    def vi(s, i): i = np.asarray(i, float) % s.m; i = (s.m - 1 - i) % s.m if s.flip else i; return np.interp(i, np.arange(s.m + 1), s.v)
    def girth(s, x):
        """Girth coordinate -> v. Integer x = control corner x of the section polygon, fractions run along the following edge."""
        n = len(s.seg); st = np.r_[0, np.cumsum(np.array(s.seg) + s.nf)]; X = []; I = []
        for i in range(n): X += [i, i + .05, i + .95]; I += [st[i] - s.nf / 2 - .5, st[i], st[i] + s.seg[i] - 1]
        X += [n]; I += [st[n] - s.nf / 2 - .5]; x = np.asarray(x, float); return s.vi(np.interp(x % n, X, I))
    def uz(s, z): zz = s.P[..., 2].mean(1); a = int(np.argmax(zz)); return np.interp(-np.asarray(z, float), -zz[a:], s.u[a:])
    def zx(s, *a): a = np.array(a, float).reshape(-1, 2); return np.c_[s.uz(a[:, 0]), s.girth(a[:, 1])]
    def _ij(s, u, v): return np.interp(np.clip(u, 0, 1), s.u, np.arange(s.k)), np.interp(np.mod(v, 1), s.v, np.arange(s.m + 1))
    def _s(s, G, u, v):
        i, j = s._ij(u, v); G = np.concatenate([G, G[:, :1]], 1); return np.stack([map_coordinates(G[..., c], [i, j], order=1, mode='nearest') for c in range(3)], -1)
    def at(s, uv):
        uv = np.asarray(uv, float)
        if uv.ndim == 1: p, n = s.at(uv[None]); return p[0], n[0]
        return s._s(s.P, uv[..., 0], uv[..., 1]), norm(s._s(s.N, uv[..., 0], uv[..., 1]))
    def find(s, pts, d=None):
        """3D points -> (u,v): nearest, or projected along direction d onto the side facing d."""
        pts = np.atleast_2d(np.asarray(pts, float)); G = s.P.reshape(-1, 3); Nn = s.N.reshape(-1, 3)
        if d is not None:
            d = norm(np.asarray(d, float)); ax = g.frame(d)[:3, :2]; ok = np.flatnonzero(Nn @ d > .12); _, q = cKDTree(G[ok] @ ax).query(pts @ ax); q = ok[q]
        else: _, q = cKDTree(G).query(pts); ax = None
        uv = np.c_[s.u[q // s.m], s.v[q % s.m]]
        for _ in range(6):
            h = 1e-3; p, n_ = s.at(uv); pu = (s.at(uv + [h, 0])[0] - s.at(uv - [h, 0])[0]) / (2 * h); pv = (s.at(uv + [0, h])[0] - s.at(uv - [0, h])[0]) / (2 * h); r = pts - p
            if ax is not None: r = r @ ax; pu = pu @ ax; pv = pv @ ax
            a = (pu * pu).sum(1); b = (pu * pv).sum(1); c = (pv * pv).sum(1); e = (r * pu).sum(1); f = (r * pv).sum(1); D = np.maximum(a * c - b * b, 1e-9)
            uv = uv + np.clip(np.c_[(c * e - b * f) / D, (a * f - b * e) / D], -.02, .02); uv[:, 0] = np.clip(uv[:, 0], 0, 1)
        return uv
    def mesh(s):
        """Watertight mesh with N and UV (seam column duplicated)."""
        P = np.concatenate([s.P, s.P[:, :1]], 1); Nw = norm(s.N + s.wav); N = np.concatenate([Nw, Nw[:, :1]], 1); U, Vv = np.meshgrid(s.u, s.v, indexing='ij'); V = P.reshape(-1, 3); Nn = N.reshape(-1, 3); UV = np.c_[U.ravel(), Vv.ravel()]; F = g.grid_faces(s.k, s.m + 1); ms = [Mesh(V, F, Nn, UV)]
        for on, r, q in ((s.cap0, 0, -1), (s.cap1, s.k - 1, 1)):
            if on:
                p = s.P[r]; f = g.triangulate_ring(p); f = f if r == 0 else f[:, ::-1]; out = norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]).sum(0)); ms.append(Mesh(p, f, np.tile(out, (len(p), 1)), np.c_[np.full(len(p), s.u[r]), s.v[:-1]]))
        return join(ms)
    # --- drawing on the surface
    def path(s, uv, step=.012, closed=False):
        """Densified polyline through uv points: returns uv samples about `step` metres apart."""
        uv = np.asarray(uv, float); uv = np.r_[uv, uv[:1]] if closed else uv; uv = np.c_[uv[:, 0], np.unwrap(uv[:, 1], period=1.)]; p, _ = s.at(uv); o = []
        for a, b, pa, pb in zip(uv[:-1], uv[1:], p[:-1], p[1:]): n = max(1, int(np.ceil(np.linalg.norm(pb - pa) / step))); o.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        return np.concatenate(o + ([] if closed else [uv[-1:]]))
    def rr(s, uv0, w, h, r, ang=0., skew=0., step=.012, n=6):
        """Rounded rectangle w (along +u) x h (along +v) metres centred at uv0, following the surface -> closed uv loop."""
        q = rrect(w, h, r, n); q = np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / step))), endpoint=False)[:, None] for a, b in zip(q, np.roll(q, -1, 0))]); return s.local(uv0, q, ang, skew)
    def local(s, uv0, q, ang=0., skew=0.):
        """Local metric coordinates q (n,2) [m along +u, m along +v] around uv0 -> uv."""
        uv0 = np.asarray(uv0, float); q = np.asarray(q, float); q = np.c_[q[:, 0] + skew * q[:, 1], q[:, 1]]; a = np.radians(ang); q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        h = 2e-3; lu = np.linalg.norm(s.at(uv0 + [h, 0])[0] - s.at(uv0 - [h, 0])[0]) / (2 * h); lv = np.linalg.norm(s.at(uv0 + [0, h])[0] - s.at(uv0 - [0, h])[0]) / (2 * h); return uv0 + q / [lu, lv]
    def groove(s, uv, w=.0028, d=.009, c=.0010, closed=False, up=.004, mark=True):
        """Panel-gap cutter: slot w x d with chamfered lips c, swept along a uv path."""
        p, n = s.at(uv)
        if mark: s.marks.append(('line', np.asarray(uv), closed, w))
        t = norm(np.roll(p, -1, 0) - np.roll(p, 1, 0)) if closed else norm(np.gradient(p, axis=0))
        if not closed: p = p.copy(); p[0] -= t[0] * w * .5; p[-1] += t[-1] * w * .5
        b = norm(np.cross(t, n)); pr = np.array([(-w/2-c-up, up), (-w/2-c*.02, -c), (-w/2, -d), (w/2, -d), (w/2+c*.02, -c), (w/2+c+up, up)])
        return loft(p[:, None] + pr[None, :, :1] * b[:, None] + pr[None, :, 1:] * n[:, None], True, closed)
    def patch(s, loop, top, bottom, inset=0., rings=5, flat=0.):
        """Curved plate between the surface offsets `top` and `bottom` bounded by a closed uv loop."""
        c = loop.mean(0); f = np.linspace(1, 0, rings + 1)[:-1]; m = len(loop); uv = np.concatenate([c + (loop - c) * q for q in f] + [c[None]]); p, n = s.at(uv)
        if flat: n = norm(n * (1 - flat) + flat * n.mean(0))
        F = g.grid_faces(rings, m, False, True); i = np.arange(m); F = np.r_[F, np.stack([(rings - 1) * m + i, (rings - 1) * m + (i + 1) % m, np.full(m, rings * m)], 1)[:, ::-1]]; k = len(uv); sd = np.r_[np.stack([i, (i + 1) % m, i + k], 1), np.stack([(i + 1) % m, (i + 1) % m + k, i + k], 1)]
        return g.orient(Mesh(np.r_[p + n * top, p + n * bottom], np.r_[F, F[:, ::-1] + k, sd]))
    def frame_at(s, uv, fwd=None):
        """4x4 frames with +Y = surface normal (bolts, ports)."""
        p, n = s.at(np.atleast_2d(uv)); t = s.at(np.atleast_2d(uv) + [2e-3, 0])[0] - p if fwd is None else np.broadcast_to(np.asarray(fwd, float), p.shape); x = norm(np.cross(n, t)); z = np.cross(x, n); M = np.tile(np.eye(4), (len(p), 1, 1)); M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x, n, z, p; return M

def _man(m, keep=False):
    if keep:
        _, i, inv = np.unique(np.round(m.V / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True); to = i[inv.reshape(-1)]; fr = np.flatnonzero(to != np.arange(len(to)))
        M = mf.Manifold(mf.Mesh(vert_properties=np.concatenate([m.V, m.N, m.UV], 1).astype(np.float32), tri_verts=m.F.astype(np.uint32), merge_from_vert=fr.astype(np.uint32), merge_to_vert=to[fr].astype(np.uint32)))
    else: w = m.weld(1e-6); M = mf.Manifold(mf.Mesh(np.asarray(w.V, np.float32), np.asarray(w.F, np.uint32)))
    if M.status() != mf.Error.NoError or M.is_empty(): raise ValueError(f'not manifold: {M.status()} {len(m.F)}')
    return M.as_original()

def carve(m, cut={}, cap=None):
    """m (with N, UV) minus cutter classes {name: [Mesh]} (and/or intersected with `cap`). -> (skin with its original normals and UVs, {class: freshly cut walls})."""
    A = _man(m, True); i0 = A.original_id(); ids = {}; C = []
    for k, ms in cut.items():
        for c in ms: M = _man(c); ids[M.original_id()] = k; C.append(M)
    if C: A = A - (mf.Manifold.batch_boolean(C, mf.OpType.Add) if len(C) > 1 else C[0])
    if cap is not None: M = _man(cap); ids[M.original_id()] = 'cap'; A = A ^ M
    q = A.to_mesh(); V = np.asarray(q.vert_properties, float); F = np.asarray(q.tri_verts, np.int64); ri = np.asarray(q.run_index) // 3; cl = np.empty(len(F), object)
    for r, o in enumerate(q.run_original_id): cl[ri[r]:ri[r + 1]] = 'skin' if o == i0 else ids[o]
    def sub(a): u, inv = np.unique(a, return_inverse=True); return u, inv.reshape(-1, 3)
    u, f = sub(F[cl == 'skin']); sk = Mesh(V[u, :3], f, norm(V[u, 3:6]), V[u, 6:8]); out = {}
    for k in set(ids.values()):
        b = F[cl == k]
        if len(b): u, f = sub(b); out[k] = Mesh(V[u, :3], f).smooth(32)
    return sk, out

# ------------------------------------------------------------------ hull forms
def fuselage(nz=360):
    zk = np.array([2.50, 2.30, 1.90, 1.40, .80, .20, -.40, -1.00, -1.60, -2.15])
    #            nose                      canopy          bay                tail
    top_y = [-.070, -.030, .060, .175, .300, .375, .390, .355, .270, .130]
    sh_x  = [.014, .050, .118, .190, .245, .262, .250, .215, .180, .150]
    sh_y  = [-.075, -.050, .015, .105, .205, .275, .300, .270, .190, .085]
    ch_x  = [.030, .115, .245, .358, .425, .378, .345, .325, .305, .280]
    ch_y  = [-.088, -.088, -.080, -.060, -.030, .000, .020, .030, .030, .020]
    lo_x  = [.016, .060, .130, .195, .245, .275, .280, .260, .225, .200]
    lo_y  = [-.100, -.130, -.190, -.245, -.285, -.300, -.295, -.260, -.190, -.075]
    ke_y  = [-.103, -.140, -.210, -.275, -.325, -.345, -.335, -.295, -.215, -.090]
    z = np.concatenate([np.linspace(2.50, 2.42, 14, endpoint=False), np.linspace(2.42, -2.15, nz)]); c = lambda v, s=.10: keyed(zk, v, z, s)
    x0 = np.zeros_like(z); H = [np.c_[x0, c(top_y)], np.c_[c(sh_x), c(sh_y)], np.c_[c(ch_x), c(ch_y)], np.c_[c(lo_x), c(lo_y)], np.c_[x0, c(ke_y)]]
    mir = lambda a: a * [-1, 1]; C = np.stack(H + [mir(H[3]), mir(H[2]), mir(H[1])], 1); w = c(ch_x)
    r = np.stack([.9 * w, .028 + .10 * w, .010 + .012 * w, .03 + .10 * w, .7 * w, .03 + .10 * w, .010 + .012 * w, .028 + .10 * w], 1)
    b = np.stack([.012 * w / .5, -.030 * w / .5, -.022 * w / .5, .010 * w / .5, .010 * w / .5, -.022 * w / .5, -.030 * w / .5, .012 * w / .5], 1)
    q = poly_ring(C, r, b, [22, 34, 34, 22, 22, 34, 34, 22], 9)
    t = np.clip((z - 2.42) / .08, 0, 1); k = np.sqrt(1 - .93 * t ** 2.4)[:, None, None]; cc = q.mean(1, keepdims=True); q = cc + (q - cc) * k        # rounded nose tip
    return Skin(np.concatenate([q, np.broadcast_to(z[:, None, None], q.shape[:2] + (1,))], 2), seg=[22, 34, 34, 22, 22, 34, 34, 22], nf=9)

def nacelle(nz=250):
    """Port (+X) engine nacelle: raked intake lip -> S-duct inside, angular shoulder -> round exhaust."""
    zk = np.array([.42, .10, -.35, -.80, -1.25, -1.65, -1.95])
    A = np.array([(.432, .235), (.390, .285), (.340, .325), (.325, .335), (.345, .325), (.385, .285), (.405, .240)]); B = np.array([(.735, .205), (.755, .250), (.765, .290), (.765, .300), (.750, .285), (.725, .250), (.705, .215)])
    Cc = np.array([(.905, .015), (.935, .030), (.945, .045), (.930, .050), (.900, .048), (.858, .040), (.822, .030)]); D = np.array([(.760, -.215), (.775, -.240), (.780, -.250), (.775, -.245), (.755, -.230), (.725, -.195), (.700, -.160)])
    Ee = np.array([(.432, -.250), (.395, -.285), (.355, -.300), (.340, -.295), (.350, -.270), (.385, -.225), (.410, -.180)]); Ff = np.array([(.418, .0), (.365, .0), (.310, .01), (.290, .02), (.292, .03), (.296, .03), (.300, .03)])
    z = np.concatenate([np.linspace(.42, .36, 10, endpoint=False), np.linspace(.36, -1.95, nz)]); pts = np.stack([np.stack([keyed(zk, q[:, 0], z), keyed(zk, q[:, 1], z)], 1) for q in (A, B, Cc, D, Ee, Ff)], 1)
    e = np.clip((z + 1.0) / -.95, 0, 1)[:, None]; e = e * e * (3 - 2 * e); r = np.array([.05, .05, .022, .05, .06, .10]) * (1 - e) + np.array([.12, .13, .13, .13, .12, .12]) * e; b = np.array([.012, -.010, -.010, .010, .012, .0]) * (1 - e) + np.array([.022, .020, .020, .020, .020, .02]) * e
    seg = [24, 20, 20, 24, 18, 18]; q = poly_ring(pts, r, b, seg, 8); rake = lambda q: .42 * (q[..., 1] - .0) - .55 * (q[..., 0] - .40)
    # lip roll and inner duct: same ring family shrunk inwards, running aft to the fan face
    c0 = np.array([.640, .0]); q0 = q[0]; fw = 1.0; out = []
    for zz, k, round_ in [(-.30, .80, 1.), (-.24, .80, 1.), (-.16, .805, 1.), (-.08, .815, .97), (.00, .835, .84), (.08, .86, .60), (.16, .885, .34), (.24, .905, .14), (.30, .915, .05), (.35, .924, .01), (.40, .931, 0), (.425, .940, 0), (.437, .950, 0), (.4425, .960, 0), (.4430, .970, 0), (.440, .981, 0), (.433, .992, 0)]:
        rg = (q0 - c0) * k; a = np.arctan2(rg[:, 1], rg[:, 0]); circ = np.c_[np.cos(a), np.sin(a)] * .180 + np.array([-.035, .03]); p = c0 + rg * (1 - round_) + circ * round_; w = np.clip((zz + .06) / .44, 0, 1); w = w * w * (3 - 2 * w); out.append(np.c_[p, zz + rake(q0) * w])
    body = []
    for i in range(len(z)): w = np.clip((z[i] + .35) / .77, 0, 1); w = w * w * (3 - 2 * w); body.append(np.c_[q[i], z[i] + rake(q[i]) * w])
    return np.array(out), np.array(body)

def nac_skin():
    a, b = nacelle(); P = np.concatenate([a, b]); return Skin(P, True, True, seg=[24, 20, 20, 24, 18, 18], nf=8), len(a)

def airfoil(n=44, te=.012):
    """Ring (x: 0 LE..1 TE, y: half-thickness-normalised) starting at the upper trailing edge."""
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2; y = 5 * (.2969 * np.sqrt(x) - .126 * x - .3516 * x ** 2 + .2843 * x ** 3 - .1015 * x ** 4) * .72 + .28 * np.minimum(x / .12, np.minimum(1, (1 - x) / .55)) ** .8 * .5; y = np.maximum(y, te * x)
    return np.r_[np.c_[x[::-1], y[::-1]], np.c_[x[1:], -y[1:]]]

def blade(st, n=44, per=26, sig=1.2):
    """Lofted lifting surface. st: [(le xyz, te xyz, thickness m, up xyz)] interpolated along the span."""
    st = [np.r_[a, b, t, c] for a, b, t, c in st]; q = g.catmull(np.array(st), per * (len(st) - 1) + 1); af = airfoil(n); le, te, th, up = q[:, :3], q[:, 3:6], q[:, 6], q[:, 7:]
    ch = te - le; up = norm(up - norm(ch) * (up * norm(ch)).sum(1, keepdims=True)); return Skin(le[:, None] + ch[:, None] * af[None, :, :1] + up[:, None] * (th[:, None, None] * af[None, :, 1:]))

def wing_skin():
    U = lambda a: (np.sin(np.radians(a)), np.cos(np.radians(a)), 0.)
    return blade([((.70, .045, -.42), (.70, .045, -1.62), .150, U(0)), ((.87, .042, -.185), (.87, .042, -1.61), .100, U(2)), ((.965, .039, -.268), (.965, .038, -1.52), .092, U(2)), ((1.07, .034, -.272), (1.07, .033, -1.40), .084, U(3)), ((1.19, .026, -.196), (1.19, .025, -1.26), .075, U(3)), ((1.40, .010, -.04), (1.40, .008, -.99), .060, U(5)), ((1.66, -.020, .15), (1.66, -.022, -.66), .048, U(8)),
                  ((1.80, -.055, .27), (1.80, -.057, -.48), .043, U(26)), ((1.875, -.135, .36), (1.875, -.137, -.36), .040, U(58)), ((1.925, -.28, .47), (1.925, -.28, -.18), .034, U(74)), ((1.965, -.46, .60), (1.965, -.46, .12), .024, U(78)), ((1.98, -.53, .655), (1.98, -.53, .30), .014, U(78))])

def fin_skin():
    U = (np.cos(np.radians(26)), -np.sin(np.radians(26)), 0.)
    return blade([((.565, .16, -.98), (.565, .16, -1.86), .070, U), ((.60, .24, -1.05), (.60, .24, -1.88), .058, U), ((.72, .49, -1.36), (.72, .49, -1.97), .036, U), ((.835, .725, -1.66), (.835, .725, -2.06), .022, U), ((.85, .757, -1.72), (.85, .757, -2.07), .012, U)])

def canopy_skin(nz=150):
    zk = np.array([1.52, 1.30, 1.00, .60, .20, -.15, -.42, -.60]); z = np.linspace(1.52, -.60, nz); c = lambda v, s=.07: keyed(zk, v, z, s)
    bw = c([.020, .105, .178, .232, .246, .225, .165, .10]); by = c([.140, .150, .190, .235, .270, .285, .290, .30]); ty = c([.152, .234, .378, .545, .625, .600, .475, .390]); sw = c([.012, .070, .128, .178, .192, .165, .100, .05]); sf = .66
    H = [np.c_[0 * z, ty], np.c_[sw, by + (ty - by) * sf], np.c_[bw, by], np.c_[bw * .8, by - .16], np.c_[0 * z, by - .18]]; m = lambda a: a * [-1, 1]; C = np.stack(H + [m(H[3]), m(H[2]), m(H[1])], 1); k = bw / .24
    q = poly_ring(C, np.stack([.12 * k, .085 * k, .01 * k, .02 * k, .05 * k, .02 * k, .01 * k, .085 * k], 1), np.stack([.012 * k, .012 * k, 0 * k, 0 * k, 0 * k, 0 * k, .012 * k, .012 * k], 1), [24, 26, 8, 8, 8, 8, 26, 24], 9)
    return Skin(np.concatenate([q, np.broadcast_to(z[:, None, None], q.shape[:2] + (1,))], 2), seg=[24, 26, 8, 8, 8, 8, 26, 24], nf=9)

# ------------------------------------------------------------------ detail kit
class Kit:
    def __init__(s): s.p = {}; s.sym = False
    def add(s, mat, *ms, sym=None, grp='static'):
        sym = (s.sym and grp == 'static') if sym is None else sym
        for m in ms:
            if m is None or not len(m.F): continue
            m = m if m.N is not None else m.smooth(35); s.p.setdefault((grp, mat), []).append(m)
            if sym: s.p[(grp, mat)].append(m.mirror('x'))
    def merged(s): return {k: join(v) for k, v in s.p.items()}

def strip(s, uv, w, top, bot, bev=.0015, closed=False):
    """Solid band following a surface path (frames, seals, light blades)."""
    p, n = s.at(uv); t = norm(np.roll(p, -1, 0) - np.roll(p, 1, 0)) if closed else norm(np.gradient(p, axis=0)); b = norm(np.cross(t, n)); h = w / 2; e = bev * .3
    pr = np.array([(-h, -bot), (-h, top - bev), (-h + e, top - e), (-h + bev, top), (h - bev, top), (h - e, top - e), (h, top - bev), (h, -bot)]); return loft(p[:, None] + pr[None, :, :1] * b[:, None] + pr[None, :, 1:] * n[:, None], True, closed).smooth(50)

@functools.lru_cache(None)
def _screw(r=.0045): return lathe([(0, -.0011), (r * .44, -.0011), (r * .5, .0002), (r * .84, .0005), (r * .98, .0001), (r, -.003)], 14).smooth(40)
def screws(s, uv, r=.0045):
    uv = np.atleast_2d(uv); s.marks.append(('dot', uv, r)); m = _screw(r); return g.scatter(m, s.frame_at(uv))
def along(s, uv, sp, closed=True):
    """Evenly spaced points (sp metres) on a uv path."""
    q = np.r_[uv, uv[:1]] if closed else uv; p, _ = s.at(q); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(round(d[-1] / sp))); x = np.linspace(0, d[-1], n, endpoint=not closed); return np.c_[np.interp(x, d, q[:, 0]), np.interp(x, d, q[:, 1])]

def hatch(s, K, cut, uv0, w, h, r=.010, ang=0., skew=0., tone=None, sp=.055, latch=0, gap=.0024, scr=True):
    """Removable panel: groove outline, flush screws, optional latches and tone/finish change (rgb multiplier, roughness offset)."""
    L = s.rr(uv0, w, h, r, ang, skew); cut.append(s.groove(L, gap, .007, .0009, closed=True)); s.marks.append(('fill', L, tone))
    if scr: K.add('screw', screws(s, along(s, s.rr(uv0, w - .024, h - .024, max(.004, r - .012), ang, skew), sp)))
    for q in np.linspace(-.3, .3, latch) if latch else []:
        l = s.rr(s.local(uv0, [[q * w, h / 2 - .032]], ang, skew)[0], .030, .013, .006, ang); cut.append(s.groove(l, .0016, .004, .0005, closed=True, mark=False)); K.add('screw', strip(s, s.path(s.local(uv0, [[q * w - .008, h / 2 - .032], [q * w + .008, h / 2 - .032]], ang, skew), .004), .006, .0006, .001, .0004))

PALE, RED = (.66, .665, .67), (.46, .12, .085)
def mark(s, uv, w=.004, rgb=PALE, closed=False, dash=None):
    """Painted service marking (line work only). dash=(on, off) metres."""
    if dash is None: s.marks.append(('paint', np.asarray(uv), closed, w, rgb)); return
    p, _ = s.at(uv); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; f = lambda x: np.c_[np.interp(x, d, uv[:, 0]), np.interp(x, d, uv[:, 1])]
    for a in np.arange(0, d[-1] - dash[0], sum(dash)): s.marks.append(('paint', f(np.linspace(a, a + dash[0], 4)), False, w, rgb))
def tri(s, uv0, r, w=.0045, rgb=PALE, ang=0.): mark(s, s.local(uv0, [(r * np.cos(np.radians(a)), r * np.sin(np.radians(a))) for a in (0, 120, 240)], ang), w, rgb, True)

def louvre(s, K, cut, uv0, w, h, n, ang=0., skew=0., depth=.034, tilt=.018, mat='graphite', lip=True):
    """Recessed grille with n tilted blades."""
    L = s.rr(uv0, w, h, .008, ang, skew); cut.append(s.patch(L, .02, -depth, flat=.7)); s.marks.append(('soot', L, w, h)); bl = []
    for x in np.linspace(-w / 2, w / 2, n + 2)[1:-1]:
        q = s.local(uv0, np.c_[np.full(7, x), np.linspace(-h / 2 - .002, h / 2 + .002, 7)], ang, skew); p, nn = s.at(q); t = norm(s.at(s.local(uv0, [[x + .003, 0]], ang, skew))[0] - s.at(s.local(uv0, [[x - .003, 0]], ang, skew))[0]); a = p - nn * .0016 - t * tilt * .3; b = p - nn * tilt * 1.15 + t * tilt * .75; e = norm(np.cross(b - a, p[-1] - p[0])) * .0012; bl.append(loft(np.stack([a - e, a + e * .2 + nn * .001, a + e, b + e, b - e], 1)))
    K.add(mat, join(bl).smooth(40))
    if lip: K.add('graphite', strip(s, s.rr(uv0, w + .010, h + .010, .012, ang, skew), .010, .0016, .004, .0008, True)); K.add('screw', screws(s, along(s, s.rr(uv0, w + .034, h + .034, .02, ang, skew), .07), .0036))
    return L

def rcs(s, K, cut, uv0, n=2, ang=0., sym=False):
    """Flush reaction-control block: heat-resistant insert with n scarfed nozzles."""
    w, h = .034 + .040 * n, .058; L = s.rr(uv0, w, h, .014, ang); cut.append(s.patch(L, .02, -.022, flat=1.)); s.marks.append(('soot', L, .05, h)); ins = s.patch(s.rr(uv0, w - .005, h - .005, .012, ang), -.0012, -.016, flat=.0); M = s.frame_at(s.local(uv0, np.c_[(np.arange(n) - (n - 1) / 2) * .040, np.zeros(n)], ang))
    noz = lathe([(.0132, .0022), (.0146, .0016), (.0150, -.004), (.0150, -.012), (.0040, -.030), (.0036, -.030), (.0122, .0012)], 40, closed=True).smooth(30); holes = [cyl(.0146, .05, n=32).tf(m) for m in M]; K.add('ceramic', g.diff(ins, *holes).smooth(30), sym=sym); K.add('burnt', g.scatter(noz, M), sym=sym); K.add('gap', g.scatter(cyl(.012, .003).move(y=-.026), M), sym=sym); K.add('screw', screws(s, along(s, s.rr(uv0, w - .014, h - .014, .008, ang), .036), .0026), sym=sym)

def slot_light(s, K, cut, uv0, w, h, mat, ang=0., skew=0., seg=9, sym=False):
    """Recessed light blade: dark reflector channel, segmented emitters, clear lens strip."""
    L = s.rr(uv0, w, h, h * .45, ang, skew, step=.008); cut.append(s.patch(L, .02, -.020, flat=.2)); s.marks.append(('fill', L, None))
    for i in range(seg): x = (i + .5) / seg - .5; K.add(mat, s.patch(s.rr(s.local(uv0, [[x * (w - h * .6), 0]], ang, skew)[0], w / seg * .94, h * .52, h * .2, ang, skew, step=.006), -.008, -.013, rings=2), sym=sym)

# ------------------------------------------------------------------ assemblies
def _both(f): return [f(1), f(-1)]
def build_fuselage(K):
    s = fuselage(); gap, bay = [], []; Lz = lambda *a, c=False: gap.append(s.groove(s.path(s.zx(*a), closed=c), closed=c))
    ringx = lambda z, a, b, n=9: [(z, x) for x in np.linspace(a, b, n)]
    for z in (2.14, 1.66, -1.62, -1.90): Lz(*ringx(z, 0, 8, 33)[:-1], c=True)
    saw = lambda z, a, b, n=5, d=.035: [(z + (d if i % 2 else 0), x) for i, x in enumerate(np.linspace(a, b, n))]
    Lz(*ringx(-.615, -.92, .92, 9)); [Lz(*saw(z, 2.12, 5.88, 9)) for z in (.46, -.12, -.72, -1.24)]
    for q in (lambda x: x, lambda x: 8 - x):
        Lz((1.06, q(.80)), (1.06, q(1.12)), (1.09, q(1.6)), (1.06, q(2.12)), (1.10, q(2.5)), (1.06, q(3)), (1.09, q(3.5)), (1.06, q(4)))
        Lz((2.14, q(1.12)), (1.66, q(1.12)), (1.06, q(1.10)), (.46, q(1.10)), (.10, q(1.10))); Lz((2.32, q(2.13)), (1.66, q(2.12)), (.46, q(2.12)), (-.72, q(2.12)), (-1.90, q(2.12))); Lz((2.14, q(3.0)), (1.06, q(3.)), (.46, q(3)), (-.72, q(3)), (-1.90, q(3)))
        Lz((-.63, q(.62)), (-1.62, q(.62))); A = lambda z, x: s.zx((z, q(x)))[0]; f = 1 if q(1) == 1 else -1
        hatch(s, K, gap, A(1.88, 1.46), .26, .066, tone=(.93, .02), latch=2); hatch(s, K, gap, A(1.37, 1.50), .36, .094, .02, skew=.25 * f, tone=(.42, .10), latch=3)
        hatch(s, K, gap, A(1.90, 2.55), .30, .075, tone=(1.06, -.03)); hatch(s, K, gap, A(1.36, 2.50), .38, .105, tone=(.95, .03), latch=3); hatch(s, K, gap, A(.77, 2.52), .40, .13, .02, skew=-.2 * f, tone=(.45, .10), latch=3)
        hatch(s, K, gap, A(.78, 3.52), .44, .135, tone=(1.04, 0)); hatch(s, K, gap, A(.17, 3.50), .40, .13, tone=(.96, .02), latch=2); hatch(s, K, gap, A(-.42, 3.5), .42, .14, tone=(.44, .10)); hatch(s, K, gap, A(-.98, 3.5), .36, .13, tone=(1.03, 0)); hatch(s, K, gap, A(1.36, 3.5), .42, .125, tone=(1.02, 0), latch=2)
        hatch(s, K, gap, A(1.99, .52), .10, .042, .02, tone=(.9, .05), sp=.03); hatch(s, K, gap, A(-1.76, .55), .13, .10, tone=(.9, .05))
        tri(s, A(1.005, 1.42), .017); tri(s, A(1.005, 1.42), .007, .003, RED); [mark(s, s.local(A(1.785, .50), [(a * .072, b * .030), (a * .072, b * .044), (a * .056, b * .044)]), .003) for a in (-1, 1) for b in (-1, 1)]; mark(s, s.path(s.zx((.56, q(1.12)), (.56, q(1.86)))), .009, RED); mark(s, s.path(s.zx((-.66, q(1.0)), (-1.58, q(1.0)))), .003, PALE, dash=(.035, .025))
        for z in (.66, .80, .94):           # shark-gill heat exhausts
            louvre(s, K, bay, A(z, 1.52), .056, .132, 3, skew=.45 * f, depth=.040, tilt=.016, lip=False); K.add('graphite', strip(s, s.rr(A(z, 1.52), .066, .142, .013, skew=.45 * f), .009, .0022, .004, .001, True))
        slot_light(s, K, bay, A(1.95, 1.80), .40, .015, 'led_w', seg=11); slot_light(s, K, bay, A(1.62, 1.80), .12, .015, 'led_w2', seg=3)
        rcs(s, K, bay, A(1.785, .50), 2); rcs(s, K, bay, A(1.80, 3.35), 2); K.add('screw', screws(s, along(s, s.path(s.zx((1.60, q(1.17)), (1.12, q(1.17)))), .05, False)))
        for z0, z1, x in ((2.10, 1.70, 1.17), (2.10, 1.70, 2.24), (1.62, 1.10, 2.24), (1.02, .50, 2.24), (2.10, 1.70, 3.10), (1.62, 1.10, 3.10), (1.02, .5, 3.1), (.42, -.08, 3.1), (-.16, -.68, 3.1), (-1.28, -1.58, 3.1), (-1.66, -1.86, 2.24), (-1.66, -1.86, .30)): K.add('screw', screws(s, along(s, s.path(s.zx((z0, q(x)), (z1, q(x)))), .062, False), .004))
        pr = s.frame_at(s.zx((2.215, q(2.62))), (0, 0, 1))[0]; K.add('ti', join([cyl(.010, .006, .002).move(y=.002), tube(g.catmull([(0, 0, 0), (0, .022, .0), (0, .032, .012), (0, .034, .060), (0, .034, .115)], 40), np.r_[np.full(30, .0042), np.linspace(.0042, .0020, 10)], 14)]).tf(pr))
    for z in (2.105, 1.625, -1.655): K.add('screw', screws(s, along(s, s.path(s.zx(*ringx(z, 0, 8, 33)[:-1]), closed=True), .055), .004))
    K.add('screw', screws(s, along(s, s.path(s.zx(*ringx(1.695, 0, 8, 33)[:-1]), closed=True), .055), .004))
    # chin sensor turret window
    c = s.zx((1.93, 4))[0]; L = s.rr(c, .17, .12, .03); bay.append(s.patch(L, .02, -.03, flat=1)); K.add('lens', s.patch(s.rr(c, .156, .106, .024), -.002, -.012).smooth(30)); K.add('graphite', strip(s, s.rr(c, .186, .136, .038), .018, .0025, .004, .001, True)); K.add('screw', screws(s, along(s, s.rr(c, .186, .136, .038), .035), .003))
    # cockpit, mechanical bay, tail recess
    zc = np.linspace(1.42, -.10, 60); w = np.interp(zc[::-1], np.array([1.52, 1.30, 1.00, .60, .20, -.15])[::-1], np.array([.020, .105, .178, .232, .246, .225])[::-1])[::-1] - .024; poly = np.r_[np.c_[w, zc], np.c_[-w, zc][::-1]]; ck = extrude(poly, 1.3).tf(R('x', 90)).move(y=.400)
    c = s.zx((-1.10, 0))[0]; BL = s.rr(c, .90, .27, .030); bay.append(s.patch(BL, .08, -.175, flat=1.)); s.marks.append(('soot', BL, .10, .27)); K.add('graphite', strip(s, s.rr(c, .922, .292, .042), .022, .0030, .004, .0012, True)); K.add('screw', screws(s, along(s, s.rr(c, .922, .292, .042), .046), .0036))
    e = s.P[-1]; cc = e.mean(0); bay.append(loft(np.stack([cc + (e - cc) * k + [0, 0, d] for k, d in ((.93, -.02), (.90, .0), (.86, .30))])))
    sk, wl = carve(s.mesh(), {'gap': gap, 'bay': bay, 'tub': [ck]}); K.add('skin_f', sk); [K.add(k, v) for k, v in wl.items()]
    # dorsal blade antennas, belly strake
    for z, x, h_ in ((-1.76, 0, .085), (.62, 4, .07), (-.42, 4, .05)):
        M = s.frame_at(s.zx((z, x)), (0, 0, 1))[0]; K.add('graphite', blade([((0, -.004, .055), (0, -.004, -.055), .012, (1, 0, 0)), ((0, h_ * .5, .03), (0, h_ * .5, -.06), .009, (1, 0, 0)), ((0, h_, -.012), (0, h_, -.062), .005, (1, 0, 0))], 18, 10).mesh().tf(M)); K.add('screw', join([_screw(.003).tf(M @ T(a, .0, b)) for a in (-.014, .014) for b in (-.04, 0, .04)]))
    return s

def build_bay(K):
    """Exposed dorsal bay: tanks, plumbing, harness, valve block, heat exchanger. Floor at y~.19, z -.66..-1.54, |x|<.13."""
    y = lambda z: np.interp(z, [-1.55, -1.1, -.6], [.285, .345, .385])
    for z in (-.90, -1.27):          # machined ribs with lightening holes
        rib = extrude(rrect(.256, .040, .004), .010, .0015); rib = g.diff(rib, *[cyl(.011, .05, axis='z').move(x=a) for a in np.linspace(-.105, .105, 6)]); K.add('alu', rib.move(y=y(z) - .055, z=z), box(.254, .006, .034, .0015).move(y=y(z) - .036, z=z)); K.add('screw', join([_screw(.0036).move(a, y(z) - .0325, z + b) for a in np.linspace(-.115, .115, 7) for b in (-.009, .009)]))
    dome = lambda r, L: lathe(np.r_[np.c_[r * np.sin(np.linspace(0, np.pi / 2, 10)), -L / 2 - r * .6 * np.cos(np.linspace(0, np.pi / 2, 10))], np.c_[r * np.cos(np.linspace(0, np.pi / 2, 10)), L / 2 + r * .6 * np.sin(np.linspace(0, np.pi / 2, 10))]], 48, 'z').smooth(40)
    K.add('ti', dome(.040, .24).move(-.080, .262, -1.075)); K.add('steel', *[torus(.0405, .0022, 48, 8, 'z').move(-.080, .262, z) for z in (-.985, -1.075, -1.165)], *[cyl(.010, .024, .002, 6, 'z').move(-.080, .262, z) for z in (-.920, -1.232)])
    for i, z in enumerate((-1.36, -1.455)): K.add('gold', sphere(.041, 48, 24).move(-.076, .250, z)); K.add('steel', cyl(.010, .020, .002, 6).move(-.076, .293, z), torus(.0415, .0018, 48, 8).move(-.076, .250, z), tube(g.catmull([(-.076, .302, z), (-.070, .316, z), (-.040, .318, z), (-.012, .300, z + .01), (-.010, .27, z + .02)], 30), .0036, 10))
    K.add('steel', tube(g.catmull([(.004, .285, -.64), (.004, .285, -.80), (.004, .270, -.90), (.004, .270, -1.20), (-.010, .262, -1.32), (-.004, .262, -1.62)], 90), .0165, 20)); K.add('graphite', *[join([cyl(.0195, .016, .002, 28, 'z'), box(.052, .007, .014, .001).move(y=-.002), cyl(.0032, .012, .0006, 6).move(.022, .005), cyl(.0032, .012, .0006, 6).move(-.022, .005)]).move(.004, yy, z) for z, yy in ((-.70, .285), (-.80, .285), (-.985, .270), (-1.12, .270), (-1.42, .262))])
    for i, x in enumerate((.034, .046, .057)): K.add('copper' if i == 1 else 'steel', tube(g.catmull([(x, .30, -.64), (x, .30, -.72 - .02 * i), (x + .004, .29, -.86), (x + .002, .285, -1.10), (x + .02, .285, -1.19 - .012 * i), (x + .03, .262, -1.24), (x + .03, .25, -1.33)], 80), .0042, 12))
    K.add('alu', g.diff(box(.070, .050, .13, .004), *[cyl(.007, .02, axis='y').move(a, .025, b) for a in (-.018, .018) for b in (-.045, -.015, .015, .045)]).move(.090, .262, -1.00)); K.add('steel', *[cyl(.0095, .014, .0015, 6).move(.090 + a, .291, -1.00 + b) for a in (-.018, .018) for b in (-.045, -.015, .015, .045)]); K.add('screw', *[_screw(.0036).move(.090 + a, .2875, -1.0 + b) for a in (-.030, .030) for b in (-.058, 0, .058)])
    K.add('black', box(.078, .056, .15, .005).move(.086, .255, -1.415)); K.add('alu', *[box(.074, .022, .0022, .0006).move(.086, .292, z) for z in np.linspace(-1.484, -1.346, 22)])
    K.add('black', box(.060, .044, .11, .004).move(-.082, .272, -.765)); K.add('gold', *[cyl(.0085, .016, .001, 20, 'z').move(-.082 + a, .272 + b, -.702) for a in (-.016, .016) for b in (-.010, .011)])
    r = np.random.default_rng(5)
    for j in range(7):
        a = r.uniform(-.005, .005, 2); y0 = .300; K.add('cable_o' if j == 2 else 'cable', tube(g.catmull([(-.082 + a[0] * 3, .272 + a[1] * 2, -.695), (-.080 + a[0], .285 + a[1], -.665 + .004 * j), (-.040 + a[0], .306 + a[1], -.69), (-.026 + a[0] * 1.2, .306 + a[1], -.80), (-.028 + a[0], .300 + a[1], -1.02), (-.030 + a[1], .298 + a[0], -1.25), (-.024 + a[0], .285 + a[1], -1.40), (.05 + a[0], .285 + a[1] * 2, -1.46)], 110), .0032 + .0008 * (j % 3), 9))
    K.add('black', *[torus(.0105, .0016, 24, 6, 'z').scale(1, 1, 2.2).move(-.027, .3, z) for z in (-.78, -.86, -.95, -1.04, -1.13, -1.22, -1.31)]); K.add('led_a', *[cyl(.0024, .003, .0008, 12).move(.112, .288, z) for z in (-.955, -.985)])
    K.add('copper', coil(.012, .0022, .05, 7, axis='z').move(.10, .262, -1.20)); K.add('alu', box(.24, .004, .86, .001).move(0, .206, -1.10))

def build_canopy(K):
    s = canopy_skin(); z = s.P[:, 0, 2]; k = int(np.argmin(abs(z + .10))); m = s.m; n = 24 + 9 + 26 + 4; P = s.P[:, ::-1] if s.flip else s.P; Nn = s.N[:, ::-1] if s.flip else s.N; ix = np.r_[np.arange(m - 9 - n, m), np.arange(0, n)]   # upper dome only
    G = P[2:k + 2][:, ix]; F = g.grid_faces(k, len(ix)); gl = Mesh(G.reshape(-1, 3), F, Nn[2:k + 2][:, ix].reshape(-1, 3)); fl = np.einsum('ij,ij->i', gl.fn(), gl.N[gl.F[:, 0]]).sum() < 0; K.add('glass', Mesh(gl.V, F[:, ::-1] if fl else F, gl.N))
    def arch(zz, x=1.95, d=0.):      # evenly spaced along the arc; the crown leads the feet by d
        v0, v1 = s.girth(-x), s.girth(x); v1 = v0 + ((v1 - v0 + .5) % 1 - .5) if abs((v1 - v0 + .5) % 1 - .5) > .3 else v0 + (v1 - v0) % 1; v1 = v1 if v1 - v0 < .8 else v1 - 1
        f = np.linspace(0, 1, 90); return np.c_[s.uz(zz + d * np.sin(np.pi * f) ** 2), v0 + (v1 - v0) * f]
    for q in (lambda x: x, lambda x: 8 - x):
        rail = s.path(s.zx(*[(zz, q(1.90)) for zz in np.linspace(1.497, -.10, 30)]), .010); K.add('seal', strip(s, rail, .066, .0022, .012, .001)); K.add('frame', strip(s, rail, .046, .0075, .014, .003)); K.add('frame', strip(s, rail, .040, -.012, .030, .003))
        p, nn = s.at(along(s, s.path(s.zx((1.38, q(1.90)), (-.05, q(1.90)))), .058, False)); fr = s.frame_at(along(s, s.path(s.zx((1.38, q(1.90)), (-.05, q(1.90)))), .058, False)); fr[:, :3, 3] += nn * .0076; K.add('screw', g.scatter(_screw(.0040), fr))
    for zz, d in ((.93, .10), (-.085, 0.)): a = arch(zz, 1.93, d); K.add('seal', strip(s, a, .060, .0018, .010, .001)); K.add('frame', strip(s, a, .040, .0068, .012, .003), strip(s, a, .034, -.010, .034, .004)); u = along(s, a, .055, False); fr = s.frame_at(u); fr[:, :3, 3] += s.at(u)[1] * .0069; K.add('screw', g.scatter(_screw(.0038), fr))
    # opaque aft fairing with vents
    r = Skin(P[k:], True, True, seg=s.seg, nf=s.nf); gap, bay = [], []
    for q in (lambda x: x, lambda x: 8 - x): louvre(r, K, bay, r.zx((-.27, q(.93)))[0], .15, .085, 6, depth=.03, tilt=.014)
    gap.append(r.groove(r.path(r.zx(*[(-.165, x) for x in np.linspace(-1.95, 1.95, 25)])))); gap.append(r.groove(r.path(r.zx((-.165, 0), (-.40, 0), (-.56, 0))))); K.add('screw', screws(r, along(r, r.path(r.zx(*[(-.19, x) for x in np.linspace(-1.9, 1.9, 25)])), .05, False), .004)); K.add('strobe', r.patch(r.rr(r.zx((-.47, 0))[0], .05, .022, .010), .004, -.004).smooth(40))
    sk, w = carve(r.mesh(), {'gap': gap, 'bay': bay}); q = (sk.V[sk.F][..., 2].min(1) > P[k, 0, 2] - 1e-4); K.add('graphite', Mesh(sk.V, sk.F[~q], sk.N)); K.add('tub', Mesh(sk.V, sk.F[q], sk.N)); [K.add(a, b) for a, b in w.items()]
    zb = P[k, 0, 2]; K.add('black', box(.20, .30, .030, .008).move(0, .33, zb + .016), *[box(.05, .16, .05, .008).move(a * .15, .30, zb + .02) for a in (-1, 1)]); K.add('steel', *[tube([(a * .075, .16, zb + .036), (a * .075, .50, zb + .036)], .007, 12) for a in (-1, 1)])

def build_cockpit(K):
    cush = lambda x, y, z, b: box(x, y, z, b, 4); seat = lambda m: m.rot('x', -40, (0, -.06, .02)).move(y=-.07, z=.38)
    K.add('graphite', seat(extrude(np.r_[g.catmull([(-.13, 0), (-.165, .12), (-.17, .34), (-.12, .52), (-.075, .62)], 24), g.catmull([(.075, .62), (.12, .52), (.17, .34), (.165, .12), (.13, 0)], 24)], .030, .008).rot('y', 180).move(0, -.08, -.035)), box(.34, .035, .40, .012).rot('x', -8).move(0, -.185, .60))
    K.add('leather', seat(cush(.20, .22, .045, .02).move(0, .07, .0)), seat(cush(.21, .21, .045, .02).move(0, .30, .0)), seat(cush(.15, .12, .05, .022).move(0, .50, .005)), *[seat(cush(.055, .36, .075, .024).rot('y', a * -18).move(a * .135, .19, .02)) for a in (-1, 1)], cush(.22, .05, .17, .02).rot('x', -8).move(0, -.155, .53), cush(.22, .05, .17, .02).rot('x', -8).move(0, -.132, .71), *[cush(.05, .06, .34, .02).rot('x', -8).move(a * .135, -.14, .61) for a in (-1, 1)])
    K.add('strap', *[seat(tube(g.catmull([(a * .055, .47, .03), (a * .06, .36, .038), (a * .058, .18, .038), (a * .02, .02, .055)], 30), 1., profile=np.array([(-.019, -.0012), (.019, -.0012), (.019, .0012), (-.019, .0012)]))) for a in (-1, 1)]); K.add('steel', seat(cyl(.022, .012, .003, axis='z').move(0, .03, .062)))
    K.add('black', extrude(np.array([(-.02, -.10), (.16, -.12), (.17, .03), (.10, .072), (-.05, .085), (-.10, .066), (-.03, .03)]), .36, .008).rot('y', 90).move(0, .125, .90)); K.add('graphite', box(.40, .24, .02, .006).move(0, .02, .98), *[box(.085, .10, .62, .010).move(a * .185, -.045, .42) for a in (-1, 1)])
    dash = lambda m: m.rot('x', -14).move(0, .135, .842)
    scr = lambda w, h: Mesh([(w/2, -h/2, 0), (-w/2, -h/2, 0), (-w/2, h/2, 0), (w/2, h/2, 0)], [(0, 1, 2), (0, 2, 3)], np.tile((0, 0, -1.), (4, 1)), [(0, 1), (1, 1), (1, 0), (0, 0)])
    for x, w in ((-.095, .13), (.045, .13)): K.add('black', dash(box(w + .012, .102, .012, .004).move(x + .025, .0, .006))); K.add('screen', dash(scr(w, .088).move(x + .025, 0, -.0008)))
    for a in (-1, 1): K.add('sw', *[box(.010, .004, .010, .001).move(a * .185 + dx, .008, zz) for dx in (-.02, 0, .02) for zz in np.linspace(.26, .62, 7)][::2]); K.add('steel', *[cyl(.004, .02, .001, 12).rot('x', 12).move(a * .185 + dx, .015, zz) for dx in (-.01, .01) for zz in np.linspace(.29, .60, 5)])
    K.add('black', tube([(0.185, .0, .58), (.185, .06, .595), (.180, .105, .59)], [.014, .012, .019], 18), tube([(-.185, .0, .60), (-.185, .05, .61), (-.185, .075, .615)], [.012, .010, .024], 18))

def build_nacelle(K):
    s, nd = nac_skin(); gap, bay, bore = [], [], []; Lz = lambda *a, c=False: gap.append(s.groove(s.path(s.zx(*a), closed=c), closed=c)); A = lambda z, x: s.zx((z, x))[0]; full = lambda z: [(z, x) for x in np.linspace(0, 6, 25)[:-1]]
    for z in (.20, -.32, -.94, -1.44, -1.74): Lz(*full(z), c=True); K.add('screw', screws(s, along(s, s.path(s.zx(*full(z - .035)), closed=True), .058), .004), sym=True)
    Lz((.20, .5), (-.32, .5)); Lz((.20, 1.10), (-.32, 1.10), (-1.0, 1.1), (-1.74, 1.10)); Lz((.20, 2.12), (-.32, 2.12), (-.94, 2.12), (-1.74, 2.12)); Lz((.20, 3.0), (-.94, 3.0), (-1.74, 3.)); Lz((-1.44, 2.6), (-1.74, 2.6)); Lz((-1.44, .5), (-1.74, .5))
    hatch(s, K, gap, A(-.62, .50), .42, .22, .03, tone=(.43, .10), latch=3); hatch(s, K, gap, A(-1.18, .48), .30, .20, tone=(1.05, 0), latch=2); hatch(s, K, gap, A(-.06, 1.52), .34, .10, tone=(.94, .03), latch=2); hatch(s, K, gap, A(-.60, 1.50), .30, .11, tone=(1.05, -.02)); hatch(s, K, gap, A(-.05, 2.52), .36, .13, tone=(.43, .10), latch=3)
    hatch(s, K, gap, A(-1.18, 2.50), .32, .11, tone=(1.02, .02)); hatch(s, K, gap, A(-.08, 3.5), .34, .20, tone=(1.04, 0), latch=2); hatch(s, K, gap, A(-.62, 3.5), .42, .20, .03, tone=(.93, .03), latch=3); hatch(s, K, gap, A(-1.18, 3.5), .30, .18, tone=(.45, .1), latch=2)
    louvre(s, K, bay, A(-.62, 2.52), .34, .115, 13); louvre(s, K, bay, A(-1.595, .5), .15, .17, 6, tilt=.016); louvre(s, K, bay, A(-1.60, 2.55), .16, .10, 7, tilt=.015); louvre(s, K, bay, A(-1.60, 3.5), .15, .16, 6, tilt=.016); rcs(s, K, bay, A(-1.60, 1.55), 3)
    for q in (3.6, 6.2, 8.3): uu = float(np.interp(q, np.arange(nd), s.u[:nd])); lp = np.c_[np.full(120, uu), np.linspace(0, 1, 120, endpoint=False)]; gap.append(s.groove(lp, .0030, closed=True)); K.add('screw', screws(s, along(s, lp + [.006, 0], .046), .0036))
    for x, w, h in ((5.5, .13, .17), (.5, .12, .20), (3.5, .12, .20), (1.5, .12, .13), (2.5, .12, .13)): hatch(s, K, gap, (float(np.interp(7.2, np.arange(nd), s.u[:nd])), float(s.girth(x))), w, h, tone=(1.9, .05), sp=.04)
    for x in (.2, .8, 3.2, 3.8, 5.2, 5.8): M = s.frame_at((float(s.u[8]), float(s.girth(x))), (0, 0, 1))[0]; K.add('ti', join([cyl(.007, .004, .001, 20).move(y=.002), tube(g.catmull([(0, 0, 0), (0, .020, 0), (0, .028, .008), (0, .029, .030)], 20), .0022, 10)]).tf(M))
    for i in range(3): bay.append(s.patch(s.rr(A(.115 - .036 * i, .5), .013, .20, .006), .02, -.03, flat=.5))
    c = s.zx((-1.32, 1.5))[0]; slot_light(s, K, bay, c, .13, .012, 'led_r', seg=4)
    mark(s, s.path(s.zx((-.215, .1), (-.215, 1), (-.215, 2), (-.215, 3), (-.215, 3.9))), .009, RED); mark(s, s.rr(A(-1.18, .48), .33, .23, .02), .003, PALE, True); tri(s, A(-.40, 1.5), .018); tri(s, A(-1.505, 1.5), .016, rgb=RED); mark(s, s.path(s.zx((.13, 1.2), (.13, 1.9))), .006, PALE, dash=(.02, .012))
    e = s.P[-1]; cc = e.mean(0); bore.append(loft(np.stack([cc + (e - cc) * k + [0, 0, d] for k, d in ((.962, -.03), (.952, 0.), (.95, .10), (.90, .32), (.80, .40))])))
    sk, w = carve(s.mesh(), {'gap': gap, 'bay': bay, 'bore': bore}); u0 = s.u[nd - 5]; fu = sk.UV[sk.F, 0].max(1); d = fu < u0
    def sub(f): q, i = np.unique(f, return_inverse=True); return Mesh(sk.V[q], i.reshape(-1, 3), sk.N[q], sk.UV[q])
    K.add('skin_n', sub(sk.F[~d]), sym=True); K.add('duct', sub(sk.F[d]), sym=True); [K.add(k, v, sym=True) for k, v in w.items()]
    f = np.array([.608, .028, -.165]); sp = lathe([(0, .13), (.012, .127), (.032, .095), (.046, .05), (.052, 0), (.052, -.05)], 48, 'z').smooth(40); K.add('ti', sp.move(*f), sym=True); bl = []
    for i in range(21):
        rr = np.linspace(.048, .177, 8); tw = np.radians(np.linspace(38, 64, 8)); ch = np.linspace(.050, .072, 8); sec = []
        for r_, t_, c_ in zip(rr, tw, ch): x = np.array([-.5, -.25, .1, .5, .1, -.25]) * c_; h = np.array([0, .0035, .004, 0, 0, .0005]); sw = -.10 * (r_ - .05); sec.append(np.c_[x * np.sin(t_) + h * np.cos(t_) + sw, np.full(6, r_), x * np.cos(t_) - h * np.sin(t_)])
        bl.append(loft(np.array(sec)).rot('z', 360 * i / 21))
    K.add('ti', join(bl).smooth(40).move(*f), sym=True); K.add('gap', cyl(.176, .01, n=64, axis='z').move(f[0], f[1], f[2] - .055), sym=True); K.add('graphite', torus(.178, .006, 96, 12, 'z').move(f[0], f[1], f[2] + .05), sym=True)
    for a in (90, 210, 330): v = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]); K.add('graphite', blade([(f + v * .03 + [0, 0, .16], f + v * .03 + [0, 0, .07], .010, (-v[1], v[0], 0)), (f + v * .10 + [0, 0, .165], f + v * .10 + [0, 0, .07], .009, (-v[1], v[0], 0)), (f + v * .183 + [0, 0, .17], f + v * .183 + [0, 0, .07], .010, (-v[1], v[0], 0))], 14, 6).mesh(), sym=True)
    return s

def bell(R_exit, R_thr, L, chan=96, n=None):
    """Regeneratively cooled nozzle along -Z, exit plane at z=0. -> dict of meshes (inner wall UV: u=0 throat..1 exit)."""
    n = n or chan * 4; x = np.linspace(0, 1, 46); rad = R_thr + (R_exit - R_thr) * (1 - (1 - x) ** 1.9) ** .86 * (.90 + .10 * x); a = np.linspace(0, 2 * np.pi, n + 1); rip = (.5 + .5 * np.cos(a * chan)) ** .6; amp = .0042 * (rad / R_exit) * np.clip((1 - x) / .10, 0, 1) ** .5
    def surf(rd, ap, sgn): r = rd[:, None] - sgn * ap[:, None] * rip[None]; V = np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to((L * (1 - x))[:, None], r.shape)], -1); U, W = np.meshgrid(x, a / (2 * np.pi) * 6, indexing='ij'); return Mesh(V.reshape(-1, 3), g.grid_faces(len(x), n + 1), None, np.c_[U.ravel(), W.ravel()])
    i = surf(rad, amp, 1); o = surf(rad + .007, amp * .5, -1); c = i.V.mean(0); q = i.fn(); mid = i.V[i.F].mean(1); i = i if (q * (mid * [1, 1, 0])).sum() < 0 else Mesh(i.V, i.F[:, ::-1], None, i.UV); q = o.fn(); mid = o.V[o.F].mean(1); o = o if (q * (mid * [1, 1, 0])).sum() > 0 else Mesh(o.V, o.F[:, ::-1], None, o.UV)
    hoop = [torus(np.interp(t, x, rad) + .010, .0035 if t < 1 else .006, 128, 12, 'z').move(z=L * (1 - t)) for t in (.30, .48, .66, .84, 1.)]; man = torus(np.interp(.12, x, rad) + .020, .015, 96, 18, 'z').move(z=L * .88)
    cham = lathe([(0, L + .115), (R_thr * 1.25, L + .110), (R_thr * 1.35, L + .10), (R_thr * 1.35, L + .045), (R_thr * 1.02, L)], 72, 'z').smooth(40); cham = Mesh(cham.V, cham.F[:, ::-1], -cham.N)
    outer_ch = lathe([(R_thr + .006, L - .002), (R_thr * 1.35 + .012, L + .045), (R_thr * 1.35 + .012, L + .11), (R_thr * 1.35 + .028, L + .112), (R_thr * 1.35 + .028, L + .128), (0, L + .13)], 72, 'z')
    return dict(inner=i.smooth(30), outer=o.smooth(30), hoops=join(hoop), man=man, core=cyl(R_thr * 1.3, .004, n=64, axis='z').move(z=L + .100), cham=cham, body=outer_ch)

ENG = np.array([.560, .030, -2.250]); ENG_R = .158; AUX = np.array([0., .018, -2.235]); AUX_R = .052
def build_engine(K, s):
    e = s.P[-1]; cc = e.mean(0); d = np.r_[0, np.cumsum(np.linalg.norm(np.roll(e, -1, 0) - e, axis=1))]; E = np.r_[e, e[:1]]; rg = lambda t: np.stack([np.interp(np.mod(t, 1) * d[-1], d, E[:, i]) for i in range(2)], -1) - cc[:2]
    def petals(n, z, k, th, gap_, off): 
        out = []
        for i in range(n):
            t = np.linspace(i + gap_, i + 1 - gap_, 10) / n + off / n; q = rg(t); nn = norm(q); sec = []
            for zz, kk in zip(z, k): a = q * kk; b = a - nn * th; m = th * .25; oo = np.r_[a[:1] * .5 + b[:1] * .5, a[:1] - nn[:1] * m + (a[1:2] - a[:1]) * .0, a[:1] + (a[1:2] - a[:1]) * .12, a[1:-1], a[-1:] + (a[-2:-1] - a[-1:]) * .12, a[-1:] - nn[-1:] * m, b[::-1]]; sec.append(np.c_[oo + cc[:2], np.full(len(oo), zz)])
            m = loft(np.array(sec)).smooth(38); z0, z1 = z[0], z[-1]; out.append(Mesh(m.V, m.F, m.N, np.c_[(z0 - m.V[:, 2]) / (z0 - z1), np.arctan2(m.V[:, 1] - cc[1], m.V[:, 0] - cc[0]) / np.pi]))
        return join(out)
    z = np.linspace(-1.925, -2.215, 12); x = np.linspace(0, 1, 12); K.add('petal', petals(18, z, .955 + .012 * np.sin(np.pi * x) - .150 * x ** 1.7, .008, .022, 0.), sym=True); K.add('burnt', petals(18, z[:-1] + .004, (.918 + .012 * np.sin(np.pi * x) - .150 * x ** 1.7)[:-1], .005, .03, .5), sym=True)
    K.add('steel', *[tube([(rg(np.array([t]))[0] * .90 + cc[:2]).tolist() + [-1.80], (rg(np.array([t]))[0] * .885 + cc[:2]).tolist() + [-1.99]], .0055, 10) for t in (np.arange(18) + .5) / 18], sym=True)
    for c, R_, Rt, L, ch, sy, grp in ((ENG, ENG_R, .046, .30, 90, 1, 'bell'), (AUX, AUX_R, .016, .11, 48, 0, 'aux')):
        b = bell(R_, Rt, L, ch); f = 0 if sy else 1; hub = {'inner': 'bell_in', 'outer': 'bell_out', 'hoops': 'burnt', 'man': 'bell_man', 'core': 'core', 'cham': 'core_wall', 'body': 'ti'}
        for k, v in b.items(): K.add(hub[k] if sy or k != 'man' else 'burnt', v, grp=grp, sym=False)     # local coordinates: origin at the exit-plane centre
        if sy:
            p = []
            for a in (35, 155, 275): a = np.radians(a); v = np.array([np.cos(a), np.sin(a)]); p.append(tube(g.catmull([(v[0] * .104, v[1] * .104, .262), (v[0] * .124, v[1] * .124, .30), (v[0] * .112, v[1] * .112, .37), (v[0] * .06, v[1] * .06, .425)], 28), .0105, 14))
            K.add('steel', *p, grp=grp); K.add('graphite', *[tube([(np.cos(a) * .118, np.sin(a) * .118, .235), (np.cos(a) * .185, np.sin(a) * .170, .40)], .009, 14) for a in np.radians([95, 215, 335])], grp=grp); K.add('chrome', *[tube([(np.cos(a) * .118, np.sin(a) * .118, .235), (np.cos(a) * .1465, np.sin(a) * .1405, .305)], .0055, 14) for a in np.radians([95, 215, 335])], grp=grp)
    # tail deck around the auxiliary thruster
    K.add('graphite', extrude(superellipse_(.42, .150, 2.6), .02, .003).move(0, .012, -2.085)); K.add('alu', *[box(.085, .0022, .035, .0006).move(a * .145, y, -2.115) for a in (-1, 1) for y in np.linspace(-.026, .046, 12)]); K.add('burnt', torus(.066, .006, 64, 12, 'z').move(0, .018, -2.10)); K.add('screw', *[_screw(.0036).tf(T(a, b + .012, -2.0955) @ R('x', -90)) for a in (-.19, -.09, .09, .19) for b in (-.045, .045)])
superellipse_ = lambda w, h, p: g.superellipse(w, h, p, 64)

def _surface(s, K, name, hinge, r0, r1, grp, lines, hatches, top, sym=True, gapw=.0032):
    """Cut a hinged control surface out of a blade, engrave both faces. hinge=(A,B) points inside the blade."""
    A_, B_ = map(lambda q: np.asarray(q, float), hinge); h = norm(B_ - A_); c = .5 * (s.P[:, 0] + s.P[:, s.m // 2 if not s.flip else s.m // 2]); up = norm(np.asarray(top, float)); up = norm(up - h * (up @ h)); aft = np.cross(h, up); aft = aft if aft[2] < 0 else -aft
    def D(a, b, ra, rb, k):
        t = np.linspace(np.pi / 2, 3 * np.pi / 2, 21); sec = []
        for p, r in ((a, ra), (b, rb)): q = np.r_[np.c_[np.cos(t) * r, np.sin(t) * r], [(.7, -.09)], [(.7, .09)]]; sec.append(p + q[:, :1] * aft + q[:, 1:] * up)
        return loft(np.array(sec))
    cutter = D(A_ - h * gapw, B_ + h * gapw, r0 + gapw, r1 + gapw, 0); body = D(A_, B_, r0, r1, 0); gap = []
    for q in lines: gap.append(s.groove(q, .0034, closed=True) if isinstance(q, np.ndarray) else s.groove(s.path(s.find(list(q[1:]), q[0]))))
    for d, p, w, hh, kw in hatches: hatch(s, K, gap, s.find([p], d)[0], w, hh, **kw)
    m = s.mesh(); sk, w = carve(m, {'gap': gap, 'hinge': [cutter]}); f, w2 = carve(m, {'gap': gap}, cap=body); K.add(name, sk, sym=sym); [K.add({'hinge': 'gap'}.get(k, k), v, sym=sym) for k, v in w.items()]
    K.add(name, f, grp=grp, sym=False); [K.add({'cap': 'hingebar'}.get(k, k), v, grp=grp, sym=False) for k, v in w2.items()]; return A_, h

HINGE = {}
def build_wing(K):
    s = wing_skin(); U, Dn = (0, 1, 0), (0, -1, 0); le = lambda x: np.interp(x, [.965, 1.07, 1.19, 1.40, 1.66, 1.8], [-.268, -.272, -.196, -.04, .15, .27]); te = lambda x: np.interp(x, [.965, 1.07, 1.19, 1.40, 1.66, 1.8], [-1.52, -1.40, -1.26, -.99, -.66, -.48]); at = lambda x, c: (x, 0, le(x) + (te(x) - le(x)) * c); L = []; H = []
    for d in (U, Dn): L += [(d, *[at(x, .13) for x in np.linspace(.99, 1.72, 9)]), (d, *[at(x, .60) for x in np.linspace(.97, 1.72, 9)]), (d, at(1.22, .13), at(1.22, .60)), (d, at(1.50, .13), at(1.50, .60)), (d, at(1.72, .035), at(1.72, .97)), (d, at(1.02, .13), at(1.02, .60))]
    H += [(U, at(1.12, .37), .13, .30, dict(tone=(.44, .10), latch=2)), (U, at(1.36, .36), .17, .25, dict(tone=(1.05, 0))), (U, at(1.61, .36), .12, .22, dict(tone=(.93, .03))), (Dn, at(1.12, .37), .13, .30, dict(tone=(1.04, 0))), (Dn, at(1.36, .36), .17, .25, dict(tone=(.44, .1), latch=2))]
    a, b = np.array(at(1.03, .735)), np.array(at(1.655, .735)); a[1], b[1] = .030, -.018
    for d in (U, Dn): mark(s, s.path(s.find([at(x, .645) for x in np.linspace(1.04, 1.68, 8)], d)), .0035, PALE, dash=(.04, .03)); mark(s, s.path(s.find([at(x, .105) for x in np.linspace(1.02, 1.70, 8)], d)), .0035, PALE, dash=(.04, .03))
    fo = [(1.026, .708), *[(x, .715) for x in np.linspace(1.10, 1.60, 6)], (1.660, .71)]; [s.marks.append(('line', s.path(s.find([at(x, c) for x, c in q], d)), False, .003)) for d in (U, Dn) for q in (fo, [(1.026, .708), (1.026, .985)], [(1.660, .71), (1.660, .985)])]
    uf = s.find([at(1.775, .3)], U)[0, 0]; fold = np.c_[np.full(60, uf), np.linspace(0, 1, 60, endpoint=False)]; L += [None]; Y = lambda z, y: (1.93 + .05 * (-y - .28) / .2, y, z)
    L += [((1, .15, 0), Y(.40, -.20), Y(.02, -.20)), ((1, .15, 0), Y(.50, -.40), Y(.06, -.40)), ((1, .15, 0), Y(.33, -.20), Y(.44, -.40)), ((-1, -.15, 0), Y(.40, -.20), Y(.02, -.20)), ((-1, -.15, 0), Y(.50, -.40), Y(.06, -.40))]; L[L.index(None)] = fold
    for c in (.16, .30, .44, .58, .72): p, n = s.at(s.find([at(1.775, c)], Dn)); M = g.frame(norm(np.array(at(1.775, .2)) - np.array(at(1.775, .8)))); M[:3, 3] = p[0] - n[0] * .001; K.add('graphite', cyl(.0085, .055, .002, 24, 'z').tf(M)); K.add('steel', cyl(.0045, .064, .001, 12, 'z').tf(M))
    HINGE['flap'] = _surface(s, K, 'skin_w', (a, b), .0215, .0135, 'flap', L, H, U)
    for x in (1.10, 1.34, 1.58):    # flap actuator fairings under the wing
        p, n = s.at(s.find([at(x, .62)], Dn)); M = np.eye(4); M[:3, 3] = p[0]; z = norm(np.array(at(x + .10, .7)) - np.array(at(x, .3))); K.add('graphite', loft(np.stack([np.c_[superellipse_(.030 * k, .046 * k, 2.4) + [0, -.008 * k], np.full(64, q)] for q, k in zip(np.linspace(.17, -.20, 15), np.maximum(.04, np.sin(np.linspace(.03, np.pi - .03, 15)) ** .6))])).smooth(40).tf(M @ R('x', 2)), sym=True)
    K.add('screw', *[screws(s, along(s, s.path(s.find([at(x, c) for x in np.linspace(.99, 1.70, 8)], d)), .05, False), .0036) for d in (U, Dn) for c in (.155, .575)])
    K.add('cable', *[tube([(x, .5 * (.026 - .044 * _ss(x, 1.16, 1.70)) , te(x) + .006), (x + .004, .5 * (.026 - .044 * _ss(x, 1.16, 1.70)), te(x) - .085)], [.0022, .0009], 8) for x in (1.10, 1.30, 1.50, 1.68)])
    for d, sg in (((1, .15, 0), 1),):
        n1 = s.find([(1.93, -.30, .36)], d)[0]; loop = s.rr(n1, .085, .020, .009, 20); K.add('gap', strip(s, loop, .006, .0015, .003, .0006, True), sym=True); K.add('nav_r', s.patch(loop, .0035, -.003).smooth(40), sym=False); K.add('nav_g', s.patch(loop, .0035, -.003).smooth(40).mirror('x'), sym=False)
    return s

def build_fin(K):
    s = fin_skin(); U = np.array([np.cos(np.radians(26)), -np.sin(np.radians(26)), 0.]); L = []; X = lambda k, c: np.array([.565 + .285 * k, .16 + .597 * k, 0]) + np.array([0, 0, 1]) * ((-.98 - .74 * k) * (1 - c) + (-1.86 - .21 * k) * c)
    for d in (U, -U): L += [(d, X(.30, .10), X(.30, .60)), (d, X(.30, .12), X(.85, .14)), (d, X(.30, .60), X(.90, .60)), (d, X(.62, .12), X(.62, .60)), (d, X(.90, .05), X(.90, .95))]
    HINGE['rudder'] = _surface(s, K, 'skin_t', (X(.33, .72), X(.86, .72)), .0125, .0075, 'rudder', L, [(U, X(.46, .36), .17, .09, dict(tone=(.45, .1))), (-U, X(.46, .36), .17, .09, dict(tone=(1.05, 0)))], U)
    K.add('nav_w', s.patch(s.rr(s.find([X(.96, .55)], U)[0], .05, .010, .004), .002, -.002), sym=True); return s

# ------------------------------------------------------------------ painted wear atlases (sRGB value + roughness, in each skin's own chart)
def _ss(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
HEAT = np.array([(.50, .485, .465), (.62, .54, .36), (.53, .36, .24), (.40, .27, .37), (.27, .34, .50), (.36, .38, .40)])       # titanium temper colours (sRGB): bare -> straw -> bronze -> purple -> blue -> grey
def heat(t): t = np.clip(t, 0, 1) * (len(HEAT) - 1); return np.stack([np.interp(t, np.arange(len(HEAT)), HEAT[:, c]) for c in range(3)], -1)
def paint(s, res=800, seed=0, base=(.462, .470, .492), rear=None, lip=None, edge=.9):
    import cv2
    W, H = int(s.lu * res), int(s.lv * res); u = (np.arange(W) + .5) / W; v = (np.arange(H) + .5) / H; i, j = s._ij(u, v); I = np.broadcast_to(i[None], (H, W)).astype(np.float32); J = np.broadcast_to(j[:, None], (H, W)).astype(np.float32); wrap = lambda G: np.concatenate([G, G[:, :1]], 1).astype(np.float32)
    P = cv2.remap(wrap(s.P), J, I, cv2.INTER_LINEAR).reshape(-1, 3); nz = lambda f, o=5, sc=(1, 1, 1), q=0, **k: fbm(P * np.asarray(sc), f, o, seed=seed * 50 + q, **k).reshape(H, W).astype(np.float32)
    dn = np.linalg.norm(np.roll(s.N, -1, 1) - np.roll(s.N, 1, 1), axis=2) / np.maximum(np.linalg.norm(np.roll(s.P, -1, 1) - np.roll(s.P, 1, 1), axis=2), 1e-3); kap = cv2.remap(wrap(dn[..., None]), J, I, cv2.INTER_LINEAR)
    line = np.zeros((H, W), np.uint8); ln = np.zeros((H, W), np.uint8); soot = np.zeros((H, W), np.uint8); dots = np.zeros((H, W), np.uint8); tone = np.ones((H, W), np.float32); dr = np.zeros((H, W), np.float32); mk = np.zeros((H, W), np.uint8); mkc = np.zeros((H, W, 3), np.float32); px = lambda uv, o=0: np.round((np.c_[uv[:, 0] * W, uv[:, 1] * H + o * H]) * 16).astype(np.int32)[None]
    for m in s.marks:
        q = m[1].copy(); q[:, 1] = np.unwrap(q[:, 1], period=1.)
        for o in (-1, 0, 1):
            if m[0] == 'line': cv2.polylines(line, px(q, o), m[2], 255, 2, cv2.LINE_AA, 4); cv2.polylines(ln, px(q, o), m[2], 255, 3, cv2.LINE_8, 4)
            elif m[0] == 'paint': k = np.zeros((H, W), np.uint8); cv2.polylines(k, px(q, o), m[2], 255, max(1, int(round(m[3] * res))), cv2.LINE_AA, 4); mk = np.maximum(mk, k); mkc[k > 0] = m[4]
            elif m[0] == 'soot': cv2.fillPoly(soot, px(q, o), 255, cv2.LINE_AA, 4)
            elif m[0] == 'dot':
                for a in px(q, o)[0]: cv2.circle(dots, tuple(int(x) for x in a), int(m[2] * 1.5 * res * 16), 255, -1, cv2.LINE_AA, 4)
            elif m[2] is not None: k = np.zeros((H, W), np.uint8); cv2.fillPoly(k, px(q, o), 1, cv2.LINE_8, 4); tone[k > 0] = m[2][0]; dr[k > 0] = m[2][1]
    n, lab = cv2.connectedComponents((ln == 0).astype(np.uint8), connectivity=4); r = np.random.default_rng(100 + seed); tone *= (1 + r.uniform(-.045, .045, n).astype(np.float32))[lab]; dr += r.uniform(-.035, .045, n).astype(np.float32)[lab]
    g8 = lambda a, q: cv2.GaussianBlur(a.astype(np.float32) / 255, (0, 0), q); crev = np.clip(g8(line, 3.0) * 1.0, 0, 1); wide = np.clip(g8(line, 12) * 2.4, 0, 1); dk = np.clip(g8(dots, 2.0) * 1.1, 0, 1)
    def smear(a, L): x = np.arange(4 * L, dtype=np.float32); kr = np.exp(-x / L); kr = np.r_[kr[::-1], np.zeros(len(kr) - 1, np.float32)]; kr /= kr.sum(); return cv2.filter2D(a.astype(np.float32), -1, kr[None][:, ::-1].copy()[:, ::-1], borderType=cv2.BORDER_REPLICATE)
    fine = _ss(nz(55, 3, (1, 1, .10), 3), -.05, .55); streak = np.clip(smear(np.maximum(line, dots) / 255. * fine, int(.055 * res)) * 9, 0, 1); st = np.clip(smear(soot / 255. * (.35 + fine), int(.16 * res)) * 2.0, 0, 1)
    n1 = nz(2.2, 5, q=1); n2 = nz(14, 5, q=2); n3 = nz(70, 3, q=4); grain = nz(420, 2, (1, 1, .06), 5); n4 = nz(190, 2, (1, 1, .55), 6); wear = _ss(kap, 9, 42) * np.maximum(_ss(n2 * .8 + n3 * .55 + n4 * .5, .10, .20), .22 * _ss(n2 + n4 * .6, -.3, .5)) * edge; chip = _ss(np.clip(g8(line, 1.6) * 3, 0, 1) * 1.0 + n3 * 1.5 + n2 * .9, 1.28, 1.42) * .8
    grime = np.clip(crev * (.55 + .8 * n2) + wide * .22 * (1 + n1) + streak * .45 + dk * .55 + _ss(n1 + .45 * n2, .18, .75) * .18, 0, 1)
    val = tone * (1 + .040 * n1 + .025 * n2 + .030 * grain); col = np.asarray(base, np.float32)[None, None] * val[..., None]; rough = .285 + dr + .060 * n1 + .050 * n2 + .035 * n3 + .035 * grain
    a = (mk.astype(np.float32) / 255 * (.55 + .45 * _ss(n2 + .8 * n3, -.42, -.12)))[..., None]; col = col * (1 - a) + mkc * a * (1 + .1 * n2[..., None]); rough += .12 * a[..., 0]; scr = np.zeros((H, W), np.float32)
    for _ in range(int(900 * W * H / 6e6)): a = r.uniform(0, [W, H]); th = r.normal(0, .35); L = r.exponential(34) + 6; b = a + L * np.array([np.cos(th), np.sin(th)]); cv2.line(scr, tuple(int(x) for x in a), tuple(int(x) for x in b), float(r.uniform(.15, .7)), 1, cv2.LINE_AA)
    if rear is not None:
        z = P[:, 2].reshape(H, W); t = _ss(-z, rear[0], rear[1]) * (.92 + .5 * n1 + .22 * n2); m = _ss(-z + .05 * n1, rear[0] - .02, rear[0] + .10)[..., None] * .80; col = col * (1 - m) + heat(np.clip(t, 0, 1)).astype(np.float32) * .92 * m; rough += .05 * m[..., 0]
    if lip is not None: q = _ss(np.broadcast_to(u[None], (H, W)), lip[0], lip[0] + .002) * (1 - _ss(np.broadcast_to(u[None], (H, W)), lip[1], lip[1] + .002)); col = col * (1 + .28 * q[..., None]); rough -= .07 * q
    br = np.clip(wear + chip * .55 + scr * .20, 0, 1)[..., None]; col = col * (1 - br) + np.array([.74, .742, .745], np.float32) * br; col = col * (1 - .62 * grime[..., None]) * (1 - np.array([.80, .82, .86], np.float32) * st[..., None] * .85); rough = rough + .26 * grime + .30 * st - .07 * br[..., 0] + .05 * scr
    return (np.clip(col, 0, 1) * 255 + .5).astype(np.uint8), (np.clip(rough, .08, .95) * 255 + .5).astype(np.uint8)

# ------------------------------------------------------------------ build + cache
CACHE = '/dev/shm/hs_cache'
@functools.lru_cache(None)
def _model():
    """{(group, material): Mesh}, {skin: (rgb8, rough8, lu, lv)}, hinges - cached on disk keyed by this file's source."""
    key = hashlib.md5(open(__file__, 'rb').read() + open(g.__file__, 'rb').read()).hexdigest()[:12]; f = f'{CACHE}/rival_{key}.npz'
    if os.path.exists(f):
        d = np.load(f); M = {}
        for k in d['keys']: a = k.split('|'); q = lambda x: d[f'{k}#{x}'] if f'{k}#{x}' in d else None; M[(a[0], a[1])] = Mesh(q('V'), q('F'), q('N'), q('UV'))
        return M, {k: (d[f'tex#{k}#c'], d[f'tex#{k}#r'], *d[f'tex#{k}#l']) for k in d['tex']}, {k: (d[f'h#{k}'][0], d[f'h#{k}'][1]) for k in ('flap', 'rudder')}
    K = Kit(); s = build_fuselage(K); build_bay(K); build_canopy(K); build_cockpit(K); K.sym = True; n = build_nacelle(K); build_engine(K, n); w = build_wing(K); t = build_fin(K); M = K.merged(); X = {}; nd = nac_skin()[1]
    for k, a, kw in (('skin_f', s, dict(seed=1)), ('skin_n', n, dict(seed=2, rear=(1.52, 1.97), lip=(n.u[nd - 6], n.u[nd + 8]))), ('skin_w', w, dict(seed=3)), ('skin_t', t, dict(seed=4))): c, r = paint(a, **kw); X[k] = (c, r, a.lu, a.lv)
    o = {'keys': np.array([f'{a}|{b}' for a, b in M]), 'tex': np.array(list(X))}
    for (a, b), m in M.items():
        for q in ('V', 'N', 'UV'):
            if getattr(m, q) is not None: o[f'{a}|{b}#{q}'] = getattr(m, q).astype(np.float32)
        o[f'{a}|{b}#F'] = m.F.astype(np.int32)
    for k, x in X.items(): o[f'tex#{k}#c'], o[f'tex#{k}#r'], o[f'tex#{k}#l'] = x[0], x[1], np.array(x[2:])
    for k, h in HINGE.items(): o[f'h#{k}'] = np.array(h)
    os.makedirs(CACHE, exist_ok=True); tmp = f'{f}.{os.getpid()}.npz'; np.savez(tmp, **o); os.replace(tmp, f)
    import glob, time
    for q in glob.glob(f'{CACHE}/rival_*.npz'):
        if q != f and time.time() - os.path.getmtime(q) > 300: os.remove(q)
    return M, X, dict(HINGE)

# ------------------------------------------------------------------ materials
def _bm(a, uvs=None, half=False):
    import mitsuba as mi
    a = np.asarray(a, np.float32); a = a[..., None] if a.ndim == 2 else a; d = {'type': 'bitmap', 'bitmap': mi.Bitmap(np.ascontiguousarray(a.astype(np.float16)) if half else a), 'raw': True}
    if half: d['format'] = 'fp16'
    if uvs is not None: d['to_uv'] = mi.ScalarTransform4f().scale([uvs[0], uvs[1], 1])
    return d
@functools.lru_cache(None)
def _micro(): o = micro('orange'); b = micro('brushed'); c = micro('scratch', seed=3); return o * 9e-6 + b * 1.1e-5 - c * 1.3e-5
@functools.lru_cache(None)
def mat(k, q=0, lod=0):
    """Module materials. q: quantised emission level 0..20 (engine, strobe)."""
    e = q / 20.; dk = lambda c, r, m=1., **a: Mat(color=c, rough=worn(r, a.pop('amt', .18)), metal=m, uv=a.pop('uv', .3), **a)
    if k in ('skin_f', 'skin_n', 'skin_w', 'skin_t', 'duct'):
        c, r, lu, lv = _model()[1]['skin_n' if k == 'duct' else k]
        if lod: import cv2; z = (c.shape[1] // 2, c.shape[0] // 2); c = cv2.resize(c, z, interpolation=cv2.INTER_AREA); r = cv2.resize(r, z, interpolation=cv2.INTER_AREA)
        c = srgb(c.astype(np.float32) / 255); r = np.minimum(r.astype(np.float32) / 255 + .12 * (lod > 0), 1)       # lod 1: the micro relief is smaller than a pixel, so it becomes roughness instead of sparkle
        if k == 'duct': c = np.clip(c * .28 + np.array([.018, .019, .020]), 0, 1); r = np.clip(r + .10, 0, 1)
        b = {'type': 'principled', 'base_color': _bm(c, half=True), 'roughness': _bm(r, half=True), 'metallic': .66 if k != 'duct' else .3, 'specular': .5, 'clearcoat': .35, 'clearcoat_gloss': .93}
        return Mat(uv=1., raw={'type': 'twosided', 'bsdf': b if lod else {'type': 'bumpmap', 'arbitrary': _bm(_micro(), (lu / .22, lv / .22)), 'scale': 1., 'bsdf': b}})
    if k in ('petal', 'bell_out'):
        t = np.linspace(0, 1, 256)[None]; n = fbm(np.c_[np.tile(np.arange(256) / 40, 256), np.repeat(np.arange(256) / 12, 256)], 1., 4, seed=9).reshape(256, 256); c = heat(np.clip((.08 + .85 * t if k == 'petal' else .95 - .72 * t) + .16 * n, 0, 1)); c = c * (.86 + .3 * n[..., None]); return Mat(color=np.clip(c, 0, 1).astype(np.float32), rough=np.clip(.33 + .22 * n, .1, 1).astype(np.float32), metal=1., uv=1.)
    if k == 'bell_in':
        u = np.linspace(0, 1, 256)[None]; v = (np.arange(256)[:, None] + .5) / 256; st = .55 + .45 * np.cos(v * 2 * np.pi * 15); n = fbm(np.c_[np.tile(np.arange(256) / 50, 256), np.repeat(np.arange(256) / 9, 256)], 1., 4, seed=4).reshape(256, 256); T_ = np.clip(1.06 - u * 1.02 + .10 * n, 0, 1.1) * (.55 + .45 * e ** .5)
        L = (np.maximum(T_ - .22, 0) / .85) ** 3.2 * 13. * (.30 + .70 * st) * e; E = np.stack([L, L * np.clip(.10 + .52 * T_ ** 2.2, 0, 1), L * np.clip(.012 + .30 * T_ ** 5, 0, 1)], -1); c = heat(np.clip(.98 - .62 * u + .2 * n, 0, 1)) * (.55 + .2 * n[..., None])
        return Mat(color=np.clip(c, 0, 1).astype(np.float32), rough=.42, metal=1., uv=1., emit=_bm(E) if q else None)
    if k == 'core': return Mat(color=(.02, .02, .02), emit=tuple(np.array([95, 80, 70]) * e ** 1.3)) if q else Mat(color=(.03, .025, .02), rough=.6)
    if k == 'core_wall': return Mat(color=(.1, .08, .07), rough=.5, emit=tuple(np.array([26, 14, 6]) * e ** 1.4)) if q else Mat(color=(.06, .05, .045), rough=.6, metal=1.)
    if k == 'glass': return Mat(raw={'type': 'thindielectric', 'int_ior': 1.6, 'specular_transmittance': {'type': 'rgb', 'value': [.66, .69, .72]}, 'specular_reflectance': {'type': 'rgb', 'value': [.90, .95, 1.]}})
    if k == 'screen':
        r = np.random.default_rng(3); a = np.zeros((128, 256, 3), np.float32); a[:] = (.004, .010, .014); y = 64 + np.cumsum(r.normal(0, 2, 200)); 
        for i in range(200): a[int(np.clip(y[i], 8, 119)), 20 + i % 200] = (.3, 1.2, 1.5)
        a[::16, 12:244] += (.01, .05, .07); a[8:120, 12:244:24] += (.01, .05, .07); a[100:112, 16:90] = (.9, .12, .08); a[14:26, 180:240] = (.15, .7, .9); return Mat(color=(.01, .01, .012), rough=.15, coat=1., uv=1., emit=_bm(a * 1.3))
    em = {'led_w': (13, 15, 18), 'led_w2': (3, 3.5, 4.2), 'led_r': (16, .5, .25), 'nav_r': (18, .45, .2), 'nav_g': (.5, 14, 4.), 'nav_w': (12, 12.5, 13), 'led_a': (3.4, 1.2, .1), 'sw': (.55, .75, .9)}
    if k in em: return Mat(color=(.4, .4, .4), rough=.3, emit=em[k])
    if k == 'strobe': return Mat(color=(.35, .36, .38), rough=.12, coat=1., emit=(90 * e, 94 * e, 100 * e)) if q else Mat(color=(.35, .36, .38), rough=.12, coat=1.)
    return {'graphite': lambda: dk((.050, .052, .058), .40, .85), 'screw': lambda: dk((.20, .20, .205), .34, uv=.05), 'gap': lambda: Mat(color=(.022, .021, .020), rough=.7), 'bay': lambda: dk((.075, .078, .082), .55, .7, amt=.25, uv=.2), 'tub': lambda: dk((.028, .029, .031), .6, 0.), 'bore': lambda: dk((.085, .070, .060), .55, 1.),
            'hingebar': lambda: dk((.10, .10, .105), .42), 'ceramic': lambda: dk((.060, .056, .052), .72, 0., uv=.06, bump=micro('orange') * .0004), 'burnt': lambda: dk((.13, .112, .100), .42, uv=.12), 'ti': lambda: dk((.34, .325, .305), .30, uv=.12), 'steel': lambda: dk((.50, .495, .48), .24, uv=.12), 'chrome': lambda: dk((.72, .72, .73), .08, amt=.06), 'alu': lambda: dk((.36, .365, .37), .40, uv=.12),
            'gold': lambda: dk((.55, .36, .13), .30, uv=.12), 'copper': lambda: dk((.52, .27, .17), .32, uv=.12), 'black': lambda: Mat(color=(.022, .022, .024), rough=worn(.5), uv=.12), 'cable': lambda: Mat(color=(.016, .016, .017), rough=.55), 'cable_o': lambda: Mat(color=(.42, .10, .02), rough=.5), 'frame': lambda: dk((.055, .057, .063), .33, .9), 'seal': lambda: Mat(color=(.012, .012, .012), rough=.8), 'bell_man': lambda: dk((.26, .21, .17), .34, uv=.12),
            'lens': lambda: Mat(color=(.006, .007, .010), rough=.03, coat=1., coat_gloss=1., spec=.8), 'leather': lambda: Mat(color=(.030, .029, .030), rough=worn(.55), bump=micro('orange') * .0006, uv=.06), 'strap': lambda: Mat(color=(.10, .012, .010), rough=.75)}[k]()

# ------------------------------------------------------------------ public API
LENGTH, SPAN, HEIGHT = 4.76, 3.97, 1.29          # bounds: x +-1.987, y -.531..+.760, z -2.260..+2.500
NOZZLES = [((ENG[0], ENG[1], ENG[2]), (0., 0., -1.), ENG_R), ((-ENG[0], ENG[1], ENG[2]), (0., 0., -1.), ENG_R), (tuple(AUX), (0., 0., -1.), AUX_R)]      # exit-plane centre, exhaust direction, radius (at rest)
RCS = [((sx * .071, .062, 1.785), (sx * .34, .92, .21)) for sx in (1, -1)] + [((sx * .139, -.199, 1.80), (sx * .37, -.91, .16)) for sx in (1, -1)] + [((sx * .812, .126, -1.60), (sx * .86, .50, -.12)) for sx in (1, -1)]
SEAT = dict(hip=(0., -.050, .47), eye=(0., .48, .03), back_recline_deg=40., facing=(0., 0., 1.), feet=(0., -.16, 1.18), stick=(.180, .10, .59), throttle=(-.185, .075, .615), max_width=.40, helmet_radius=.14)     # joint targets for an adult pilot
CANOPY = dict(z=(1.50, -.10), top=(0., .625, .20), half_width=.246, bow_z=.93, glass='thin tinted; render(volpath=True) lets key light into the cockpit')
LIGHTS = dict(blades=[(.208, -.067, 1.95), (-.208, -.067, 1.95)], nav_red=(1.95, -.30, .36), nav_green=(-1.95, -.30, .36), strobe=(0., .43, -.47))

def controls(t):
    """Idle control motion at time t: (flap deg L, R, rudder deg, gimbal (pitch, yaw) deg, strobe 0..1)."""
    s = lambda f, p: np.sin(2 * np.pi * f * t + p); st = max(0., 1 - (t % 1.25) / .09) + max(0., 1 - ((t - .16) % 1.25) / .07)
    return 2.2 * s(.31, .4) + 1.0 * s(.83, 1.), -2.2 * s(.31, .4) + 1.0 * s(.71, 2.), 1.8 * s(.27, 1.3), (1.1 * s(.63, 0.), 1.1 * s(.52, 1.1)), float(np.clip(st, 0, 1))

def parts(t=0., throttle=1., flap=None, rudder=None, gimbal=None, strobe=None, canopy=True, lod=0):
    """[(Mesh, Mat)] of the whole craft at time t, centred at the origin, facing +Z. throttle 0..1 drives the engine glow (with a small combustion flicker).
    flap=(left, right) deg trailing-edge-down positive, rudder deg, gimbal=(pitch, yaw) deg and strobe 0..1 override the idle motion of controls(t). canopy=False drops the glass (for inserts).
    lod=1 (craft under ~400 px long): no fasteners, half-resolution wear atlases."""
    M, _, H = _model(); fl, fr, ru, gi, sb = controls(t); fl, fr = (fl, fr) if flap is None else flap; ru = ru if rudder is None else rudder; gi = gi if gimbal is None else gimbal; sb = sb if strobe is None else strobe
    fk = throttle * (1 + .05 * np.sin(t * 143.) + .04 * np.sin(t * 87. + 1)) if throttle > 0 else 0.; q = int(np.clip(round(fk * 18), 0, 20)); hot = ('bell_in', 'core', 'core_wall'); mx = np.diag([-1., 1, 1, 1]); o = []
    for (grp, k), m in M.items():
        if (k == 'glass' and not canopy) or (lod and k == 'screw'): continue
        mt = mat(k, q) if k in hot else mat(k, int(round(sb * 20))) if k == 'strobe' else mat(k, 0, lod) if k[:4] in ('skin', 'duct') else mat(k)
        if grp == 'static': o.append((m, mt)); continue
        if grp in ('bell', 'aux'): c = ENG if grp == 'bell' else AUX; piv = np.array([0, 0, .33 if grp == 'bell' else .12]); G = T(*piv) @ R('x', gi[0]) @ R('y', gi[1]) @ T(*-piv); X = [T(*c) @ G] + ([T(-c[0], c[1], c[2]) @ G @ mx] if grp == 'bell' else [])
        elif grp == 'flap': p, a = H['flap']; X = [T(*p) @ R(a, -fl) @ T(*-p), mx @ T(*p) @ R(a, -fr) @ T(*-p)]
        else: p, a = H['rudder']; X = [T(*p) @ R(a, ru) @ T(*-p), mx @ T(*p) @ R(a, -ru) @ T(*-p)]
        o += [(m.tf(x), mt) for x in X]
    return o
