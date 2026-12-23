"""Ballistic hot particles: sparks, embers, lift-off grit. Closed form in time (gravity + linear drag, bounces solved per particle),
so any frame is standalone.  S = emit(...);  rgb = composite(out, cam, S, t)   or   scene.add_parts(meshes(S, t))   or   scene.instance(rock, debris(S, t, size)).

Trajectory: x(s) = x0 + vt s + (v0 - vt)(1 - e^(-k s))/k with vt = wind + gravity/k. Ground hits are bracketed + bisected and restart the arc with
restitution/friction and a fixed random scatter. Streaks are the true path during the shutter, colour cools like a black body."""
import numpy as np
from ..core import geo as g
from ..core.timeline import rng, smooth
from . import volumes as V

def _arc(x0, v0, k, vt, s):
    s = s[..., None]; k = k[..., None]; e = np.exp(-k * s); return x0 + vt * s + (v0 - vt) * (1 - e) / k, vt + (v0 - vt) * e
class Sparks:
    """Event table: arc b of particle i starts at time T[i,b] from X[i,b] with velocity U[i,b]."""
    def __init__(s, birth, X0, V0, life, size, k, vt, ground_y, bounce, friction, nb, heat, r):
        n = len(birth); s.birth, s.life, s.size, s.k, s.heat = birth, life, size, k, heat; s.vt = np.broadcast_to(vt, (n, 3)) if np.ndim(vt) == 1 else vt; s.T = np.full((n, nb + 1), 1e9); s.X = np.zeros((n, nb + 1, 3)); s.U = np.zeros((n, nb + 1, 3)); s.T[:, 0] = birth; s.X[:, 0] = X0; s.U[:, 0] = V0; s.ground = ground_y; s.r = r
        if ground_y is None: return
        for b in range(nb):
            left = np.clip(birth + life - s.T[:, b], 0, None) * (s.T[:, b] < 1e8); u = np.linspace(0, 1, 25)[1:]; hit = np.zeros(n); found = np.zeros(n, bool); lo = np.zeros(n)
            for q in u:   # first crossing
                y = _arc(s.X[:, b], s.U[:, b], k, s.vt, left * q)[0][:, 1]; new = (~found) & (y < ground_y) & (left > 0); hit[new] = (left * q)[new]; found |= new; lo = np.where(found, lo, left * q)
            hi = hit.copy()
            for _ in range(16): m = (lo + hi) / 2; y = _arc(s.X[:, b], s.U[:, b], k, s.vt, m)[0][:, 1]; dn = y < ground_y; hi = np.where(dn, m, hi); lo = np.where(dn, lo, m)
            x, v = _arc(s.X[:, b], s.U[:, b], k, s.vt, hi); sp = np.linalg.norm(v, axis=1); j = r.normal(size=(n, 3)) * (sp * .16)[:, None]; w = v * [friction, -bounce, friction] + j * [1, .5, 1]; w[:, 1] = np.abs(w[:, 1]) * (.5 + r.random(n)); x[:, 1] = ground_y + 1e-3; stop = w[:, 1] < .12; w[stop] *= .15; s.T[found, b + 1] = (s.T[:, b] + hi)[found]; s.X[found, b + 1] = x[found]; s.U[found, b + 1] = w[found]
    def at(s, t):
        """Positions and velocities of all particles at time t (scalar or per particle)."""
        t = np.broadcast_to(np.asarray(t, float), s.birth.shape); b = np.clip((s.T <= t[:, None]).sum(1) - 1, 0, s.T.shape[1] - 1); i = np.arange(len(b)); x, v = _arc(s.X[i, b], s.U[i, b], s.k, s.vt, np.maximum(t - s.T[i, b], 0))
        if s.ground is not None: x[:, 1] = np.maximum(x[:, 1], s.ground + 1e-3)
        return x, v
    def alive(s, t): a = t - s.birth; return (a >= 0) & (a < s.life)
def emit(pos, direction=(0, 1, 0), n=600, t0=0., duration=.0, speed=(4., 14.), spread=40., vel=(0, 0, 0), radius=.03, life=(.35, 1.4), size=(.0008, .0026), gravity=9.81, drag=1.1, wind=(0, 0, 0), ground_y=None, bounce=.38, friction=.62, bounces=3, heat=1., fork=.18, ring=False, seed=0):
    """n sparks born over [t0, t0+duration] at pos (point, or callable(time)->point; vel = emitter velocity inherited by the sparks) inside a cone of `spread`
    degrees about `direction` (ring=True: a flat disc perpendicular to it, for impacts / grinding / touchdown). fork = share that bursts into 3-5 fine secondary sparks."""
    r = rng(f'spark{seed}'); U = r.random((n, 9)); birth = t0 + duration * (np.arange(n) + U[:, 0]) / n; F = g.frame(g.norm(np.asarray(direction, float)))[:3, :3]; ph = 6.28318 * U[:, 1]; sp = np.radians(spread); vel = np.asarray(vel, float); f = 6.28318 * U[:, 7]
    if ring: th = np.pi / 2 - sp * (U[:, 2] ** 1.5)
    else: th = np.arccos(1 - U[:, 2] ** .8 * (1 - np.cos(sp)))
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1) @ F.T; s0 = speed[0] + (speed[1] - speed[0]) * U[:, 3] ** 1.6; P = np.array([pos(b) for b in birth], float) if callable(pos) else np.asarray(pos, float) + vel * (birth - t0)[:, None]; X = P + (np.c_[np.cos(f), np.sin(f), 0 * f] * (radius * np.sqrt(U[:, 8]))[:, None]) @ F.T
    L = life[0] + (life[1] - life[0]) * U[:, 4] ** 2; Sz = size[0] + (size[1] - size[0]) * U[:, 5] ** 2; k = drag * (.6 + 1.2 * U[:, 6]) * (np.mean(size) / Sz) ** .5; H = heat * (.7 + .3 * U[:, 5]); grav = np.array([0, -gravity, 0.]); wd = np.asarray(wind, float); S = Sparks(birth, X, d * s0[:, None] + vel, L, Sz, k, wd + grav / k[:, None], ground_y, bounce, friction, bounces, H, r)
    m = np.flatnonzero(r.random(n) < fork)
    if len(m):   # burning steel sparks burst near the end of their life
        q = np.repeat(m, r.integers(3, 6, len(m))); tb = birth[m] + L[m] * r.uniform(.45, .8, len(m)); full = np.full(n, 0.); full[m] = tb; x, v = S.at(full); L[m] = tb - birth[m] + .01; j = g.norm(r.normal(size=(len(q), 3))); w = np.linalg.norm(v[q], axis=1); C = Sparks(full[q], x[q], v[q] * .75 + j * (.25 * w + 1.2)[:, None], r.uniform(.06, .26, len(q)), Sz[q] * .55, k[q] * 1.7, wd + grav / (k[q] * 1.7)[:, None], ground_y, bounce, friction, bounces, np.minimum(H[q] * 1.15, 1.2), r)
        for a in ('birth', 'life', 'size', 'k', 'heat', 'vt', 'T', 'X', 'U'): setattr(S, a, np.concatenate([getattr(S, a), getattr(C, a)]))
    return S
def join(*S):
    o = S[0]; r = Sparks.__new__(Sparks); r.ground = o.ground; r.r = o.r
    for a in ('birth', 'life', 'size', 'k', 'heat', 'vt', 'T', 'X', 'U'): setattr(r, a, np.concatenate([getattr(s, a) for s in S]))
    return r
def blackbody(T):
    """Linear Rec.709 chromaticity of a black body (K), max channel = 1."""
    T = np.asarray(T, float) / 100; gr = np.where(T <= 66, 99.47 * np.log(np.maximum(T, 1)) - 161.12, 288.1 * np.maximum(T - 60, 1) ** -.0755); b = np.where(T >= 66, 255, np.where(T <= 19, 0, 138.52 * np.log(np.maximum(T - 10, 1e-3)) - 305.04)); r = np.where(T <= 66, 255, 329.7 * np.maximum(T - 60, 1) ** -.1332); c = np.clip(np.stack([r, gr, b], -1) / 255, 0, 1); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def temperature(S, t, hot=2700., cold=1050.):
    a = np.clip((t - S.birth) / S.life, 0, 1); return cold + (hot * np.minimum(S.heat, 1.15) - cold) * (1 - a ** 1.3)
def _seg(S, t, shutter, k):
    on = (t - S.birth > 0) & (t - shutter - S.birth < S.life); i = np.flatnonzero(on); return i, [np.stack(S.at(np.clip(t - shutter * (1 - j / k), S.birth, S.birth + S.life))[0], 0)[i] for j in range(k + 1)]
def streaks(out, cam, S, t, shutter=1 / 96., brightness=1., hot=2700., cold=1050., k=3, trans=None):
    """Additive layer (H,W,3). trans(P (n,3)) -> (n,) dims sparks behind dust (see grains)."""
    i, P = _seg(S, t, shutter, k)
    if not len(i): return np.zeros((*out['depth'].shape, 3), np.float32)
    T = temperature(S, t, hot, cold)[i]; a = np.clip((t - S.birth[i]) / S.life[i], 0, 1); tw = .75 + .25 * np.sin(t * 90 + i * 2.39); L = np.linalg.norm(P[-1] - P[0], axis=1); Cc = blackbody(T) * (42. * brightness * (T / 2700.) ** 5 * (1 - smooth(a, .8, 1.)) * tw * np.clip(.30 / np.maximum(L, .06), .35, 2.2))[:, None]; sz = S.size[i]
    if trans is not None: Cc = Cc * trans(P[len(P) // 2])[:, None]
    A = np.concatenate(P[:-1]); B = np.concatenate(P[1:]); taper = lambda j: (.35 + .65 * j / k); return V.lines(out, cam, A, B, np.tile(sz, k), np.concatenate([Cc * taper(j) for j in range(k)]), np.concatenate([Cc * taper(j + 1) for j in range(k)]))
def composite(out, cam, S, t, **kw):
    """Depth-tested additive sparks with motion-blur streaks and depth of field -> new linear rgb."""
    return (np.asarray(out['rgb'], np.float32) + streaks(out, cam, S, t, **kw)).astype(np.float32)
def grains(out, cam, S, t, sun_dir, sun_rgb, sky_rgb, albedo=(.34, .21, .13), shutter=1 / 96., lights=(), trans=None, size_gain=1., near=2.5, seed=0):
    """Opaque sunlit grit and pebbles on spark trajectories, smeared along their true path during the shutter -> new linear rgb. size of emit() = grain radius (m).
    trans(P (n,3)) -> (n,) transmittance of the dust between camera and grain (see flow.Flow.trans). near = nothing closer to the lens than this (m)."""
    i, P = _seg(S, t, shutter, 2); rgb = np.asarray(out['rgb'], np.float32)
    if not len(i): return rgb
    r = np.random.default_rng(seed + 11); n = len(S.birth); a, m, b = P; L = np.linalg.norm(b - a, axis=1); sz = S.size[i] * size_gain; al = np.clip(2 * sz / (2 * sz + L), 0, 1); al = al * smooth(t - S.birth[i], 0, .05) * (1 - smooth((t - S.birth[i]) / S.life[i], .9, 1.)); al = al * smooth(np.linalg.norm(m - cam.pos, axis=1), near * .6, near); al = al if trans is None else al * trans(m)
    v = g.norm(m - cam.pos); c = v @ np.asarray(sun_dir); lit = .5 + .5 * np.sqrt(np.clip((1 - c) / 2, 0, 1)); lit = (.25 + .75 * r.random(n)[i]) * lit; E = np.asarray(sun_rgb) * (.40 * lit)[:, None] / np.pi * 2. + np.asarray(sky_rgb) * .8
    for x, y, z, r0, *I in lights: d2 = ((m - [x, y, z]) ** 2).sum(1) + r0 ** 2; E = E + np.asarray(I) * (.5 / d2)[:, None]
    C = np.asarray(albedo) * (.55 + .9 * r.random(n)[i])[:, None] * E; A_ = np.concatenate([a, m]); B_ = np.concatenate([m, b]); w = np.tile(sz * .62, 2); al = np.tile(al, 2)[:, None]; C = np.tile(C, (2, 1)); d = V.lines(out, cam, A_, B_, w, al.repeat(3, 1) * 1.6)[..., :1]; q = V.lines(out, cam, A_, B_, w, al * 1.6 * C) / np.maximum(d, 1e-6); k = 1 - np.exp(-d); return (rgb * (1 - k) + q * k).astype(np.float32)
def meshes(S, t, shutter=1 / 96., bins=5, thick=1.6, brightness=1., hot=2700., cold=1050.):
    """Thin emissive streak meshes [(Mesh, Mat)] grouped into temperature bins: use in the path tracer when sparks must light/reflect in surfaces."""
    from ..rendering.materials import Mat
    i, P = _seg(S, t, shutter, 2)
    if not len(i): return []
    T = temperature(S, t, hot, cold)[i]; a = P[0]; b = P[-1]; m = P[1]; d = g.norm(b - a + 1e-9); u = g.norm(np.cross(d, [.3, .9, .2])); w = np.cross(d, u); s = S.size[i][:, None] * thick; ln = np.linalg.norm(b - a, axis=1, keepdims=True); b = a + d * np.maximum(ln, S.size[i][:, None] * 3); an = np.arange(4) * np.pi / 2; R = [np.stack([c + (np.cos(x) * u + np.sin(x) * w) * s * f for x in an], 1) for c, f in ((a, .3), (m, 1.), (b, .75))]; VV = np.concatenate(R, 1); q = np.arange(4); q1 = (q + 1) % 4; F = np.concatenate([np.stack([o + q, o + q1, o + q1 + 4], 1) for o in (0, 4)] + [np.stack([o + q, o + q1 + 4, o + q + 4], 1) for o in (0, 4)] + [np.array([[0, 2, 1], [0, 3, 2], [8, 9, 10], [8, 10, 11]])]); e = np.linspace(T.min() - 1, T.max() + 1, bins + 1); r = []
    for j in range(bins):
        k = np.flatnonzero((T >= e[j]) & (T < e[j + 1]))
        if len(k): c = (e[j] + e[j + 1]) / 2; r.append((g.Mesh(VV[k].reshape(-1, 3), (F[None] + (np.arange(len(k)) * 12)[:, None, None]).reshape(-1, 3)).smooth(1), Mat(color=(0, 0, 0), rough=1., emit=tuple(blackbody(c) * 60 * brightness * (c / 2700.) ** 5))))
    return r
def lights(S, t, groups=4, power=1., hot=2700., cold=1050.):
    """Cluster the live sparks into a few point lights [(x,y,z,r0,r,g,b)] for volumes.relight() / dust(lights=)."""
    i = np.flatnonzero(S.alive(t))
    if not len(i): return np.zeros((0, 7), np.float32)
    x = S.at(t)[0][i]; T = temperature(S, t, hot, cold)[i]; I = blackbody(T) * ((T / 2700.) ** 5 * (S.size[i] / .002) ** 2 * .07 * power)[:, None]; o = np.argsort(np.linalg.norm(x - x.mean(0), axis=1)); return np.array([(*x[q].mean(0), .15 + x[q].std(), *I[q].sum(0)) for q in np.array_split(o, groups) if len(q)], np.float32)
def debris(S, t, size=(.01, .05), spin=9.):
    """4x4 transforms for unit-size rock/gravel instances flying on the same trajectories (Scene.instance)."""
    i = np.flatnonzero(t >= S.birth); x = S.at(np.minimum(t, S.birth + S.life))[0][i]; r = np.random.default_rng(5); n = len(S.birth); ax = g.norm(r.normal(size=(n, 3)))[i]; w = (spin * r.uniform(-1, 1, n) * 57.3)[i]; s = (size[0] + (size[1] - size[0]) * r.random(n) ** 3)[i]; a = np.minimum(t - S.birth[i], S.life[i]); return [g.T(*p) @ g.R(q, e * b) @ g.S(k) for p, q, e, b, k in zip(x, ax, w, a, s)]
