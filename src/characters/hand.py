"""Bare hands of the astronaut. Anatomy and base colour: 'man_blend' (Mike Alger, CC BY 4.0, assets/licenses.json); own finger rig, contact solver, nails, knuckles, veins, pores.

  h = Hand(rig, 'L')                 hand attached to the wrist of a human.Rig (forearm bends with it)
  h.like(rig)                        copy the finger pose of the rig            h.set({...})  explicit angles in degrees
  h.wrap(sdf, press=.0008)           every finger joint flexes until the real skin surface rests on sdf(P) (world, negative inside)
  h.mesh() -> Mesh                   with mat() as material
All solving happens in the rest space of the LEFT hand: d wrist->middle knuckle, k towards the thumb, n out of the back; the right hand is its mirror image."""
import functools, numpy as np, cv2, scipy.sparse as sp
from ..core import geo as g, gltf
from . import human as H
FN = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'); norm = g.norm; sst = H.smoothstep; VER = 6; SCALE = .955
@functools.lru_cache(None)
def data():
    """dict: V, F, W (n,17: 0 forearm, 1 hand, 2+3*finger+joint), UV, Fu, gm, J (5,4,3) joints incl. tip, wrist, elbow, uv0, uv1."""
    def make():
        m = gltf.load(f'{H.ROOT}/assets/models/sketchfab/man_blend.glb'); i, p = next((i, q) for i, _, mn, q in m.prims() if mn == 'MikeAlger_Material'); sk = m.j['skins'][m.nodes[i]['skin']]; nm = [m.nodes[q]['name'].split('mixamorig_')[-1] for q in sk['joints']]; pos = {n: m.world(q)[:3, 3] for n, q in zip(nm, sk['joints'])}
        me = m.parts()[0][0]; at = p['attributes']; w = m.acc(at['WEIGHTS_0']).astype(float); w /= w.sum(1, keepdims=True); j = m.acc(at['JOINTS_0']).astype(int); col = np.full(len(nm), 1)
        for a, n in enumerate(nm):
            if n.startswith('LeftForeArm'): col[a] = 0
            for f, q in enumerate(FN):
                if n.startswith('LeftHand' + q): col[a] = 2 + 3 * f + min(int(n[len('LeftHand' + q)]) - 1, 2)
        V, F, UV = me.V, me.F, me.UV; F = F[(V[F][:, :, 0] > .590).all(1)]; W = np.zeros((len(V), 17)); np.add.at(W, (np.arange(len(V))[:, None], col[j]), w); u = np.unique(F); inv = np.full(len(V), -1); inv[u] = np.arange(len(u)); V, W, UV, F = V[u], W[u], UV[u], inv[F]
        k = np.round(V / 2e-5).astype(np.int64); _, ix, gm = np.unique(k, axis=0, return_index=True, return_inverse=True); gm = gm.reshape(-1); Fg = gm[F]; ok = (Fg[:, 0] != Fg[:, 1]) & (Fg[:, 1] != Fg[:, 2]) & (Fg[:, 0] != Fg[:, 2]); F, Fg, V, W = F[ok], Fg[ok], V[ix], W[ix]; n0 = len(V); S = sp.identity(n0, format='csr')
        for _ in range(3):
            L, F2 = H.lin_matrix(F, len(UV)); UV = L @ UV; s1, Fg2 = H.loop_matrix(Fg, S.shape[0]); gm = np.empty(len(UV), np.int64); gm[F2.ravel()] = Fg2.ravel(); F, Fg, S = F2, Fg2, s1 @ S
        f0 = norm(pos['LeftHand_013'] - pos['LeftForeArm_012']); t = (V - pos['LeftHand_013']) @ f0; ax_ = pos['LeftHand_013'] + t[:, None] * f0; V = ax_ + (V - ax_) * (1 - .26 * sst(-.018, -.040, t))[:, None]          # forearm end slims into the glove ring
        P = V.copy()
        for _ in range(3): P = P + .75 * (V - (S @ P)[:n0])
        V, W = S @ P, np.clip(S @ W, 0, None); W /= W.sum(1, keepdims=True); lo, hi = UV.min(0) - .004, UV.max(0) + .004
        return dict(V=V, F=Fg, W=W, UV=(UV - lo) / (hi - lo), Fu=F, gm=gm, J=np.array([[pos[f'LeftHand{q}{a}_0{b}'] for a, b in zip((1, 2, 3, 4), range(o, o + 4))] for q, o in zip(FN, (18, 22, 14, 26, 30))]), wrist=pos['LeftHand_013'], elbow=pos['LeftForeArm_012'], uv0=lo, uv1=hi)
    return H.cached(f'hand_{VER}', make)
@functools.lru_cache(None)
def frames():
    """Rest frame (d, k, n columns) and per finger: phalanx directions (5,3,3), dorsal direction (5,3), flexion axis (5,3)."""
    D = data(); J = D['J']; d = norm(J[2, 0] - D['wrist']); k = J[1, 0] - J[4, 0]; k = norm(k - d * (k @ d)); n = np.cross(k, d); n = n if n[1] > 0 else -n; ph = norm(J[:, 1:] - J[:, :-1]); do = np.zeros((5, 3)); ax = np.zeros((5, 3)); V, W = D['V'], D['W']
    for f in range(5):
        a = ph[f, 2]; q = V[W[:, 2 + 3 * f + 2] > .6]; t = (q - J[f, 2]) @ a / np.linalg.norm(J[f, 3] - J[f, 2]); q = q[(t > .35) & (t < .9)]; q = q - q.mean(0); q -= (q @ a)[:, None] * a; w_, e = np.linalg.eigh(q.T @ q); thin = e[:, 1]          # smallest is along the finger (0), then the nail-pad direction
        guess = n if f else norm(n * .62 + k * .55 - d * .45); v = thin * np.sign(thin @ guess); v = guess if f else norm(v + guess); v = norm(v - a * (v @ a)); do[f] = v; ax[f] = norm(np.cross(v, a))
    return np.stack([d, k, n], 1), ph, do, ax

LIM = np.array([[38, 58, 70], [82, 104, 72], [86, 106, 74], [86, 106, 74], [88, 100, 74.]])
class Hand:
    def __init__(s, rig, sd, scale=SCALE):
        D = data(); F0 = frames()[0]; X = rig.root; HF = rig[f'{sd} Hand'][:3, :3] @ rig.R[rig.idx[f'{sd} Hand']][:3, :3].T @ rig.hand_frame(sd); s.sd = sd; s.T = np.eye(4); s.T[:3, :3] = X[:3, :3] @ HF @ F0.T * scale; s.T[:3, 3] = X[:3, :3] @ rig.p(f'{sd} Hand') + X[:3, 3] - s.T[:3, :3] @ D['wrist']; s.I = np.linalg.inv(s.T)
        fd = norm(s.I[:3, :3] @ X[:3, :3] @ (rig.p(f'{sd} Hand') - rig.p(f'{sd} Forearm'))); f0 = norm(D['wrist'] - D['elbow']); s.fore = g.T(*D['wrist']) @ _h(H.rot_to(f0, fd)) @ g.T(*-D['wrist']); s.wrist_angle = float(np.degrees(np.arccos(np.clip(fd @ F0[:, 0], -1, 1))))
        s.a = np.zeros((5, 3)); s.sp = np.zeros(5); s.tw = np.zeros(5); s.dirs = None
    def set(s, flex=None, spread=None, twist=None):
        """flex (5,3) degrees; spread (5,) sideways, positive towards the thumb side; twist (5,): roll about the own axis (thumb opposition)."""
        s.dirs = None
        for k, v in (('a', flex), ('sp', spread), ('tw', twist)):
            if v is not None: setattr(s, k, np.array(v, float))
        return s
    def like(s, rig):
        """Phalanx directions of the rig's own fingers (any pose built with rig.fingers / grip / clasp)."""
        s.dirs = np.zeros((5, 3, 3))
        for f in range(5):
            P = [rig.p(f'{s.sd} Finger{f}{j}') for j in ('', '1', '2')]; P.append(rig._tip(f'{s.sd} Finger{f}2')); s.dirs[f] = norm(np.diff(np.array(P), axis=0) @ (s.I[:3, :3] @ rig.root[:3, :3]).T)
        return s
    def bones(s):
        """(17,4,4) rest -> posed, both in left rest space."""
        D = data(); J = D['J']; F0, ph, do, ax = frames(); X = np.tile(np.eye(4), (17, 1, 1)); X[0] = s.fore
        for f in range(5):
            M_ = np.eye(4)
            if s.dirs is not None:
                p = J[f, 0].copy()
                for j in range(3): R = H.rot_to(ph[f, j], s.dirs[f, j]); X[2 + 3 * f + j, :3, :3] = R; X[2 + 3 * f + j, :3, 3] = p - R @ J[f, j]; p = p + R @ (J[f, j + 1] - J[f, j])
                continue
            M_ = _about(J[f, 0], F0[:, 2] if f else do[0], -s.sp[f]) @ _about(J[f, 0], ph[f, 0], s.tw[f]) @ _about(J[f, 0], ax[f], s.a[f, 0]); X[2 + 3 * f] = M_
            for j in (1, 2): M_ = M_ @ _about(J[f, j], ax[f], s.a[f, j]); X[2 + 3 * f + j] = M_
        return X
    def points(s, sel=slice(None)):
        D = data(); W, J_ = _top(); return H.skin_points(D['V'][sel], W[sel], J_[sel], s.bones()) @ s.T[:3, :3].T + s.T[:3, 3]
    def _pts(s, f, n, seed=3, tip=0):
        """Rest samples per phalanx of finger f, on its rigid core -> [(k,3)]*3"""
        D = data(); rg = np.random.default_rng(seed); o = []
        for j in range(3): k = np.flatnonzero(D['W'][:, 2 + 3 * f + j] > .6); o.append(D['V'][rg.choice(k, min(len(k), n), replace=False)])
        return o
    def _world(s, X, P): return (P @ X[:3, :3].T + X[:3, 3]) @ s.T[:3, :3].T + s.T[:3, 3]
    def rest(s, sdf, press=.002, start=None, fingers=(1, 2, 3, 4), step=1.):
        """Lay straight-ish fingers down: only the knuckles flex, until any part of the finger touches; then the two end joints settle."""
        s.a = np.array(start if start is not None else s.a, float); b = s.a.copy()
        for f in fingers:
            Q = s._pts(f, 260); lo = lambda J: (lambda X: min(sdf(s._world(X[2 + 3 * f + j], Q[j])).min() for j in J))(s.bones())
            for j, J, lim in ((0, (0, 1, 2), LIM[f, 0]), (1, (1, 2), b[f, 1] + 14), (2, (2,), b[f, 2] + 12)):
                while s.a[f, j] < lim and lo(J) > -press: s.a[f, j] += step
        return s
    def wrap(s, sdf, press=.0008, start=None, fingers=(1, 2, 3, 4), step=1.5):
        """Flex joint after joint until the skin of that phalanx (sampled) touches. start (5,3): smallest angles."""
        s.a = np.array(start if start is not None else s.a, float)
        for f in fingers:
            Q = s._pts(f, 260)
            for j in range(3):
                a = s.a[f, j]; ok = a
                while a < LIM[f, j]:
                    s.a[f, j] = a; X = s.bones()
                    if sdf(s._world(X[2 + 3 * f + j], Q[j])).min() < -press or (j == 0 and sdf(s._world(X[3 + 3 * f], Q[1])).min() < -press - .004): break
                    ok = a; a += step
                s.a[f, j] = ok
        return s
    def press_thumb(s, sdf, tgt, press=.0006, sp=range(-30, 41, 7), fl=range(-24, 40, 7), a1=range(-6, 44, 10), a2=range(-8, 56, 10), tw=(0,), w=1.):
        """Search the thumb pose whose pad lies on the surface nearest to tgt (world) without entering the solid (all combinations at once)."""
        D = data(); J = D['J'][0]; F0, ph, do, ax = frames(); C = np.array(np.meshgrid(sp, tw, fl, a1, a2, indexing='ij'), float).reshape(5, -1).T; Q = s._pts(0, 70, 4); tip = Q[2][np.argsort(-(Q[2] @ ph[0, 2]))[:12]]; R = lambda a, v: _rod(a, v); T_, t_ = s.T[:3, :3], s.T[:3, 3]
        R0 = R(do[0], -C[:, 0]) @ R(ph[0, 0], C[:, 1]) @ R(ax[0], C[:, 2]); R1 = R0 @ R(ax[0], C[:, 3]); R2 = R1 @ R(ax[0], C[:, 4]); p1 = J[0] + R0 @ (J[1] - J[0]); p2 = p1 + R1 @ (J[2] - J[1]); W = lambda Rn, p, o, P: (np.einsum('nij,kj->nki', Rn, P - o) + p[:, None]) @ T_.T + t_
        q = np.concatenate([W(R0, np.tile(J[0], (len(C), 1)), J[0], Q[0]), W(R1, p1, J[1], Q[1]), W(R2, p2, J[2], Q[2])], 1); v = sdf(q.reshape(-1, 3)).reshape(q.shape[:2]); te = W(R2, p2, J[2], tip).mean(1); nd = 70
        e = 600 * np.maximum(0, -press - v).mean(1) + 5 * np.abs(v[:, -nd:].min(1) + press) + 1.5 * np.abs(v[:, nd:-nd].min(1)) * 0 + w * np.linalg.norm(te - tgt, axis=1) + .00004 * np.abs(C).sum(1); i = int(e.argmin()); c = C[i]; s.sp[0], s.tw[0], s.a[0] = c[0], c[1], c[2:]; s.best = (float(e[i]), tuple(c), float(np.linalg.norm(te[i] - tgt)), float(v[i].min())); return s
    def cuff(s, a=-.040, b=.009, n=200, ribs=50):
        """Knitted wristband that fits this wrist: from inside the glove ring to the heel of the hand, bends with it."""
        P = _cuff(a, b, n, ribs); w = sst(-.016, .010, P[2])[..., None]; X = s.bones(); V = P[0]; q = (V @ X[0][:3, :3].T + X[0][:3, 3]) * (1 - w) + V * w; q = q @ s.T[:3, :3].T + s.T[:3, 3]; m = g.Mesh(q.reshape(-1, 3), P[1] if np.linalg.det(s.T[:3, :3]) > 0 else P[1][:, ::-1]); return m.smooth(70)
    def mesh(s):
        D = data(); P = s.points(); F, Fu = (D['F'], D['Fu']) if np.linalg.det(s.T[:3, :3]) > 0 else (D['F'][:, ::-1], D['Fu'][:, ::-1]); N = H.vnormals(P, F); return g.Mesh(P[D['gm']], Fu, N[D['gm']], D['UV'])
def _rod(a, deg):
    """(n,3,3) rotations about one axis."""
    a = norm(np.asarray(a, float)); t = np.radians(deg)[:, None, None]; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
@functools.lru_cache(4)
def _cuff(a, b, n, ribs):
    D = data(); f0 = norm(D['wrist'] - D['elbow']); T_ = g.frame(f0)[:3, :3]; Q = (D['V'] - D['wrist']) @ T_; th = np.linspace(-np.pi, np.pi, n + 1)[:-1]; t = np.r_[np.linspace(a, b, 34), b + .0010, b + .0008, b - .0010, b - .006]; o = np.zeros((n, len(t)))
    for j, z in enumerate(t):
        k = np.abs(Q[:, 2] - z) < .0035; an, r = np.arctan2(Q[k, 1], Q[k, 0]), np.hypot(Q[k, 0], Q[k, 1]); k = r < .0465; i = np.argsort(an[k]); rr = np.interp(th, an[k][i], r[k][i], period=2 * np.pi); rr = cv2.dilate(np.tile(rr, 3)[None].astype(np.float32), np.ones((1, 13)))[0, n:2 * n]; o[:, j] = cv2.GaussianBlur(np.tile(rr, 3)[None].astype(np.float32), (0, 0), 2.5)[0, n:2 * n]
    o = cv2.GaussianBlur(np.concatenate([o] * 3).astype(np.float32), (0, 0), 1.6)[n:2 * n]; off = np.full(len(t), .0030); off[-4:] = .0024, .0010, .0004, -.0004; off[:34] += .0006 * np.exp(-((t[:34] - b) / .003) ** 2); rib = np.zeros(len(t)); rib[:34] = .00055 * sst(b, b - .003, t[:34]); o = np.minimum(o, np.interp(t, [-.012, .004], [.0305, .0445])) + off + rib * np.cos(th * ribs)[:, None] + .00022 * np.sin(t / .0011 * 2 * np.pi) * (rib > .0002); P = np.stack([np.cos(th)[:, None] * o, np.sin(th)[:, None] * o, np.broadcast_to(t, o.shape)], -1); F = g.grid_faces(n, len(t), True); m = g.Mesh(P.reshape(-1, 3), F); F = F if (m.fn() * (m.V[F].mean(1) * [1, 1, 0])).sum() > 0 else F[:, ::-1]; return D['wrist'] + P @ T_.T, F, np.broadcast_to(t, o.shape)
def _h(R): M = np.eye(4); M[:3, :3] = R; return M
def _about(p, ax, deg): return g.T(*p) @ g.R(ax, deg) @ g.T(*-np.asarray(p)) if deg else np.eye(4)
@functools.lru_cache(None)
def _top(): return H._pack(data()['W'], 5)

# ------------------------------------------------------------------ skin
def _nail(f, P):
    """(u along the nail 0 root..1 tip, v across -1..1, facing) of points near nail f."""
    J = data()['J']; _, ph, do, _ = frames(); a, v = ph[f, 2], do[f]; s_ = np.cross(a, v); L = np.linalg.norm(J[f, 3] - J[f, 2]); ln, wd = ((.0125, .0062), (.0105, .0050), (.0110, .0052), (.0105, .0049), (.0088, .0041))[f]; V, W = data()['V'], data()['W']; tip = ((V[W[:, 4 + 3 * f] > .5] - J[f, 2]) @ a).max(); q = P - J[f, 2]; return (q @ a - (tip - .0015 - ln)) / ln, (q @ s_) / wd, q @ v
@functools.lru_cache(None)
def maps(n=2048):
    def make():
        D = data(); sk = H.Skin(V=D['V'], F=D['F'], UV=D['UV'], Fu=D['Fu'], gm=D['gm']); A = H.Atlas(sk, n); P, N = A.P, A.N; J = D['J']; F0, ph, do, ax = frames(); im = gltf.load(f'{H.ROOT}/assets/models/sketchfab/man_blend.glb'); im = im.mat(0).color[..., :3]; h0 = im.shape[0]; X, Y = np.meshgrid((D['uv0'][0] + (np.arange(n) + .5) / n * (D['uv1'][0] - D['uv0'][0])) * h0 - .5, (D['uv0'][1] + (np.arange(n) + .5) / n * (D['uv1'][1] - D['uv0'][1])) * h0 - .5)
        c = A.at(cv2.remap(im.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)); c = H.MT.srgb(np.clip(c, 0, 1)).astype(np.float32); m = c.mean(0); c = m + (c - m) * .9; back = sst(-.1, .45, N @ F0[:, 2]); h = np.zeros(len(P)); r = np.full(len(P), .47)
        c = c * np.array([.97, 1.07, 1.15], np.float32) * (1 + .05 * A.noise(60, 4, 3) + .05 * A.noise(420, 3, 4))[..., None]
        W = D['W']; from scipy.spatial import cKDTree; near = cKDTree(D['V']).query(P)[1]; fin = W[near][:, 2:].reshape(-1, 5, 3).sum(2)
        for f in range(5):                                                       # knuckles: redness, transverse creases on the back, deeper creases on the palm side
            for j in (0, 1, 2):
                q = P - J[f, j]; a = norm(ph[f, max(j - 1, 0)] + ph[f, j]); u = q @ a; rad = np.linalg.norm(q - u[:, None] * a, axis=1); fc = N @ do[f]; k = np.exp(-(u / (.0085 if j else .011)) ** 2) * sst(.022, .013, rad) * (fin[:, f] > (.15 if j else -.1)); kb = k * sst(.1, .7, fc); c *= 1 - (kb * (.30 if j else .16))[:, None] * np.array([.12, .52, .50]); wb = .0009 * A.noise(170, 2, 7 + f)
                if j: cr = sum(np.exp(-(((u + wb) - o) / .00055) ** 2) * d for o, d in ((-.0040, .5), (-.0018, .9), (.0004, 1.), (.0026, .8), (.0046, .45))); h -= .00026 * cr * kb; c *= 1 - (.16 * cr * kb)[:, None]; pc = np.exp(-((u + wb * .7) / .0007) ** 2) * k * sst(-.1, -.6, fc); h -= .0005 * pc; c *= 1 - (.28 * pc)[:, None] * np.array([.6, 1., 1.])
            t = sst(.55, .0, np.abs((P - J[f, 2]) @ ph[f, 2] - np.linalg.norm(J[f, 3] - J[f, 2]) * .8) / .02) * (fin[:, f] > .5); c *= 1 - (.10 * t)[:, None] * np.array([-.2, .55, .5])          # warm finger ends
            u, v, dr = _nail(f, P); e = np.maximum(np.maximum(np.abs(v) - 1, -u - .02 + .22 * v ** 2), u - 1.02 + .10 * v ** 2); on = (fin[:, f] > .5) * (dr > .001); k = sst(.05, -.05, e) * on; fold = np.exp(-((e - .10) / .10) ** 2) * on * (u < .85); h -= .00030 * fold; h += .00022 * k * (1 - .5 * v ** 2); nc = np.array([.56, .33, .255]) * (1 - .10 * np.abs(v)[:, None]); nc = nc + (np.array([.66, .50, .42]) - nc) * (sst(.24, .10, u + .10 * v ** 2) * .55)[:, None]; nc = nc + (np.array([.72, .64, .54]) - nc) * (sst(.90, .96, u + .05 * v ** 2) * .8)[:, None]; c = c * (1 - k[:, None]) + nc * k[:, None]; c *= 1 - (.34 * fold)[:, None] * np.array([.5, 1., 1.]); r = r * (1 - k) + .24 * k; r += .05 * fold
        vein = np.zeros(len(P)); d_, k_, n_ = F0.T; uv = np.stack([(P - D['wrist']) @ d_, (P - D['wrist']) @ k_], 1); bk = back * (1 - np.clip(fin.sum(1), 0, 1))
        for pts, w in (([(-.03, .012), (.02, .006), (.05, .012), (.085, .010), (.105, .013)], .0021), ([(.02, .006), (.05, -.006), (.080, -.010), (.10, -.011)], .0018), ([(-.02, -.012), (.03, -.018), (.06, -.022), (.09, -.028)], .0016), ([(.045, .012), (.065, .022), (.09, .028)], .0014)): C = g.catmull(np.c_[np.array(pts), np.zeros(len(pts))], 120)[:, :2]; dd = cKDTree(C).query(uv + .0016 * np.stack([A.noise(55, 2, 31), A.noise(55, 2, 32)], 1))[0]; vein = np.maximum(vein, np.exp(-(dd / w) ** 2) * (w / .002))
        h += .00050 * vein * bk; c *= 1 - (.10 * vein * bk)[:, None] * np.array([1.5, .5, .2]); ten = np.zeros(len(P))
        for f in range(1, 5): a, b = D['wrist'] + d_ * .030 + k_ * (.006 * (2.4 - f)), J[f, 0]; l = np.linalg.norm(b - a); q = P - a; u = q @ (b - a) / l; dd = np.linalg.norm(np.cross(q, (b - a) / l) - ((np.cross(q, (b - a) / l) @ d_)[:, None] * d_) * 0 - np.outer(q @ n_, 0 * n_), axis=1); lat = np.abs((q - u[:, None] * (b - a) / l) @ norm(np.cross((b - a) / l, n_))); ten = np.maximum(ten, np.exp(-(lat / .0026) ** 2) * sst(0, .3, u / l) * sst(1.12, .85, u / l))
        h += .00045 * ten * bk; po = A.noise(1500, 2, 13); wr = A.noise(520, 3, 14, ridged=True); h += .00004 * po - .00010 * np.clip(wr, 0, 1) * (.4 + .6 * back); r += .05 * A.noise(200, 3, 15) - .05 * sst(.2, .8, A.noise(40, 2, 16)); c *= (1 - .05 * np.clip(wr, 0, 1))[:, None]
        return dict(c=H.u8(H.senc(A.img(c.astype(np.float32)))), n=H.u8(A.normal(h, None, 1.)), r=H.u8(np.clip(A.img(r.astype(np.float32)), .15, .9)))
    return H.cached(f'handmaps_{VER}c_{n}', make)
@functools.lru_cache(None)
def mat(): d = maps(); return H.flesh_mat(d['c'], d['n'], d['r'], .34)
