"""The one exhaust of our ship: belly jets (hover) and main engines (cruise), one volumetric fire model for every scene. Blue flames belong to the rival.

    N = [(exit centre, flow direction, exit radius m, throttle 0..1), ...]                       always the same number of nozzles in a shot; an engine that is off has throttle 0
    x = jets.over(out, cam, jets.fx(out, cam, N, t, 'hover', ground_y=0.), t)                    -> picture (linear rgb), depth tested against out['depth']
    S, T = jets.layer(out, cam, [jets.fx(...), jets.fx(...)], t)                                 -> radiance and transmittance, for scenes that composite themselves: rgb * T + S
    V.dust(..., lights=jets.lights(N, t, 'hover', 0.), inside=[jets.fx(...)])                    -> flames inside the dust; the same for flow.Flow engines
    jets.lamps(sc, N, t, 'hover', 0.)                                                            -> point lights of the path tracer (constant number and order)
    V.dust(..., emitters=jets.emitters(lambda s: N(s), 4, 0.))                                   -> where the blast lifts dust

THE MODEL  One scalar per point, the heat 0..1, made of a white-hot potential core (length grows with the throttle) inside an amber body whose edge mixes with the air. Heat picks radiance and opacity
from one ramp (deep orange, amber, straw, white), so hot is always inside and cooler outside, and the flame has a body instead of being a sum of glows. Turbulence bends the heat isolines, never the axis: the jet
is straight by construction. The eddies stream away from the nozzle at `flow` radii per second and are pre-blurred along the axis over the distance they cover while the shutter is open, which is exact motion blur.
Shock cells are soft Gaussian swellings of the core. All lengths in nozzle radii. Pure function of t."""
import functools, cv2, numpy as np
from numba import njit, prange
from ..core import geo as g
from . import volumes as V
from .volumes import _tri, _ss, FM, INF
f32 = lambda a: np.ascontiguousarray(a, np.float32)
# ================================================================== the look
RAMP = f32([  # heat | radiance r g b | opacity per nozzle radius
    (0., 1.2, .23, .014, 0.), (.08, 1.6, .33, .023, .012), (.20, 2.3, .59, .055, .055), (.36, 3.3, 1.12, .135, .19), (.54, 5.0, 2.10, .37, .48), (.70, 7.8, 4.2, 1.30, .90), (.85, 11.5, 8.1, 4.2, 1.35), (1., 15., 12.6, 9.2, 1.8)])
LIP = f32([.07, .15, .62])                                                        # blue of the unburnt lip, only in the first radius
KIND = dict(  # length and core length at full throttle | fast expansion, its length | cone | opacity | dilution | shocks, their spacing (cell) | turbulence | eddy speed (radii / s)
    hover=dict(length=36., cell=3.9, core=.56, bell=.80, bell_l=3.5, cone=.006, op=.72, dil=.60, shocks=1., turb=1.15, flow=170.),
    cruise=dict(length=22., cell=2.7, core=.58, bell=.22, bell_l=2.0, cone=.012, op=.85, dil=.60, shocks=1., turb=.9, flow=150.),
    vacuum=dict(length=33., cell=4.0, core=.38, bell=1.0, bell_l=6.0, cone=.045, op=.55, dil=1.45, shocks=1., turb=.65, flow=170.))
SHUTTER = 1 / 120.                                                                # 180 degrees at 60 frames per second
KU = (.030, .066, .034)                                                           # noise tiles per radius along the flow: large eddies, fine streaks, ground sheet
@functools.lru_cache(4)
def _ramp(n=96):
    x = np.linspace(0, 1, n); return f32(np.stack([np.interp(x, RAMP[:, 0], RAMP[:, k]) for k in range(1, 5)], 1))
@functools.lru_cache(6)
def _eddies(travel):
    """Three noise volumes averaged over `travel` (radii covered during the shutter) along the flow, contrast partly restored."""
    T = V._tex(); o = []
    for c, k in zip((0, 3, 0), KU):
        n = int(np.clip(round(travel * k * 128), 1, 48)); a = T[c]; q = np.cumsum(np.concatenate([a[-n:], a]), 0, dtype=np.float64); b = ((q[n:] - q[:-n]) / n).astype(np.float32); m = b.mean(); o.append((b - m) * min(1.8, (a.std() / b.std()) ** .7) + .5)
    return f32(o)
# ================================================================== the marchers
@njit(inline='always', **FM)
def _heat(M, h):
    h = min(max(h, 0.), 1.) * (len(M) - 1); i = min(int(h), len(M) - 2); f = h - i; return M[i, 0] + (M[i + 1, 0] - M[i, 0]) * f, M[i, 1] + (M[i + 1, 1] - M[i, 1]) * f, M[i, 2] + (M[i + 1, 2] - M[i, 2]) * f, M[i, 3] + (M[i + 1, 3] - M[i, 3]) * f
@njit(parallel=True, **FM)
def _jet(O, D, Z, J, Q, E, M, B, t, pix):
    """Q rows: 0-2 exit | 3-5 axis | 6-8 u | 9-11 v | 12 R | 13 seed | 14 length | 15 core length | 16 bell | 17 bell length | 18 cone | 19 opacity | 20 dilution | 21 shocks | 22 turbulence | 23 eddy speed | 24 distance to the ground | 25 brightness | 26 shock spacing
    -> V (n,2,4) radiance + transmittance up to the near / far limit, emission depth (n,)"""
    n = len(D); o = np.zeros((n, 2, 4), np.float32); zm = np.full(n, INF, np.float32)
    for r in prange(n):
        o[r, 0, 3] = 1.; o[r, 1, 3] = 1.; ez = 0.; ew = 0.
        for q in range(len(Q)):
            if Q[q, 25] <= 1e-4: continue
            R = Q[q, 12]; L = Q[q, 14]; Lc = Q[q, 15]; gA = Q[q, 16]; gL = Q[q, 17]; gk = Q[q, 18]; hg = Q[q, 24]; sd = Q[q, 13]; tb = Q[q, 22]; end = min(L, hg); Rb = 1.62 * (1 + gA + gk * end) * (1.6 if hg < L else 1.)
            ox = (O[0] - Q[q, 0]) / R; oy = (O[1] - Q[q, 1]) / R; oz = (O[2] - Q[q, 2]) / R; a0 = ox * Q[q, 3] + oy * Q[q, 4] + oz * Q[q, 5]; b0 = ox * Q[q, 6] + oy * Q[q, 7] + oz * Q[q, 8]; c0 = ox * Q[q, 9] + oy * Q[q, 10] + oz * Q[q, 11]
            a1 = D[r, 0] * Q[q, 3] + D[r, 1] * Q[q, 4] + D[r, 2] * Q[q, 5]; b1 = D[r, 0] * Q[q, 6] + D[r, 1] * Q[q, 7] + D[r, 2] * Q[q, 8]; c1 = D[r, 0] * Q[q, 9] + D[r, 1] * Q[q, 10] + D[r, 2] * Q[q, 11]
            A = b1 * b1 + c1 * c1 + 1e-9; C = b0 * b1 + c0 * c1; disc = C * C - A * (b0 * b0 + c0 * c0 - Rb * Rb)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = max((-C - disc) / A, 0.); s1 = (-C + disc) / A; aa = a1 if abs(a1) > 1e-7 else 1e-7; e0 = (-.25 - a0) / aa; e1 = (end - a0) / aa
            if e0 > e1: e0, e1 = e1, e0
            s0 = max(s0, e0); s1 = min(s1, e1, Z[r, 1] / R); zn = Z[r, 0] / R
            if s0 >= s1: continue
            s = s0; S0 = S1 = S2 = 0.; Tr = 1.; N0 = N1 = N2 = 0.; NT = 1.; snap = False; first = True; fq = Q[q, 23] * t; hit = .30 * _ss(0., .4, 1 - hg / L)          # the flow brakes at the ground and heats up again
            while s < s1 and Tr > .004:
                x = max(a0 + a1 * s, 0.); y = b0 + b1 * s; z = c0 + c1 * s; rho = np.sqrt(y * y + z * z); w = 1 + gA * (1 - np.exp(-x / gL)) + gk * x; fl = np.exp(-(hg - x) / (1.1 * w)); w *= 1 + .8 * fl; ds = max(.09 * w, pix * s * 1.1)
                if rho > 1.6 * w: ds = max(ds, (rho - 1.6 * w) * .8)
                if first: ds *= .1 + .9 * J[r]; first = False
                if s < zn < s + ds: ds = zn - s + 1e-5
                if s + ds > s1: ds = s1 - s + 1e-6
                m = s + .5 * ds; x = a0 + a1 * m; y = b0 + b1 * m; z = c0 + c1 * m; rho = np.sqrt(y * y + z * z); xp = max(x, 0.); w = 1 + gA * (1 - np.exp(-xp / gL)) + gk * xp; fl = np.exp(-(hg - xp) / (1.1 * w)); w *= 1 + .8 * fl
                if rho < 1.62 * w:
                    u = xp / L; k = .21 / w ** .75; U = (xp - fq) * KU[0] + sd; n0 = _tri(E, U, y * k + 3.1 * sd, z * k + 1.7 * sd, 0) - .5; n1 = _tri(E, (xp - 1.25 * fq) * KU[1] + sd, y * k * 1.7 + sd, z * k * 1.7, 1) - .5
                    am = tb * (.13 + .62 * _ss(0., .7, u)); g_ = rho / w * (1 - am * (.85 * n0 + .5 * n1)); fx = xp / Lc; p = 2. + 5. * np.exp(-1.7 * fx)      # flat-topped at the exit, bell-shaped downstream
                    ph = xp / Q[q, 26]; f = ph - np.floor(ph + .5); am2 = Q[q, 21] * np.exp(-.34 * ph) * _ss(.3, .9, ph); cell = np.exp(-(f / .22) ** 2)          # shock cells: soft, gone after a handful
                    body = np.exp(-(g_ / .90) ** p); rc = .82 * max(1 - .58 * fx, .10) * (1 + .5 * gA * (1 - np.exp(-xp / gL))) * (1 + .34 * am2 * (cell - .45)); core = np.exp(-(rho * (1 - am * (.25 * n0 + .8 * n1)) / rc) ** 2) * (1 - _ss(.7, 1.6, fx))
                    fade = 1 - _ss(.14, 1.02, u); h = body * (.56 * fade + hit * fl) + core * (.44 + .34 * am2 * (cell - .62)); h += tb * (.22 + .78 * _ss(.03, .6, u)) * min(3. * h, 1.) * (.58 * n0 + .36 * n1 - .05) * (1 - .55 * core); h = min(h, 1.) * (1 - _ss(1.15, 1.6, rho / w))
                    if h > .004:
                        c0_, c1_, c2_, ka = _heat(M, h); ka *= Q[q, 19] / w ** Q[q, 20] * _ss(-.25, .1, x) * (1 - _ss(.80, 1., u)) * max(.12, 1 + tb * (2.8 * n1 + 1.1 * n0) * (1 - .6 * core)); a = 1 - np.exp(-ka * ds); b = Q[q, 25] * (1 + .35 * am2 * (cell - .35) * core); v = Tr * a * b; lip = Tr * Q[q, 25] * np.exp(-((rho - .86) / .11) ** 2 - (x / .75) ** 2) * ds
                        k0 = v * c0_ + lip * B[0]; k1 = v * c1_ + lip * B[1]; k2 = v * c2_ + lip * B[2]; S0 += k0; S1 += k1; S2 += k2; l = k0 + k1 + k2; ez += l * m * R; ew += l; Tr *= np.exp(-ka * ds * _ss(.26, .72, h))          # thin warm gas only adds light, the dense hot part also hides what is behind it
                s += ds
                if not snap and s >= zn: N0 = S0; N1 = S1; N2 = S2; NT = Tr; snap = True
            if not snap and zn > s0: N0 = S0; N1 = S1; N2 = S2; NT = Tr
            for a, (k0, k1, k2, kt) in enumerate(((N0, N1, N2, NT), (S0, S1, S2, Tr))): v = o[r, a, 3]; o[r, a, 0] += k0; o[r, a, 1] += k1; o[r, a, 2] += k2; o[r, a, 3] = v * kt
        if ew > 0: zm[r] = ez / ew
    return o, zm
@njit(parallel=True, **FM)
def _sheet(O, D, Z, J, Q, E, M, t):
    """Thin radial sheet of fire where a jet meets the ground, the same in all directions. Q rows: 0-2 impact point | 3 radius of the jet there | 4 strength | 5 seed | 6 outer radius (in 3) | 7 eddy speed (in 3 per s) | 8 brightness"""
    n = len(D); o = np.zeros((n, 2, 4), np.float32); zm = np.full(n, INF, np.float32)
    for r in prange(n):
        o[r, 0, 3] = 1.; o[r, 1, 3] = 1.; ew = 0.; ez = 0.
        for q in range(len(Q)):
            h = Q[q, 4]
            if h <= .01: continue
            R = Q[q, 3]; Rs = Q[q, 6]; ox = (O[0] - Q[q, 0]) / R; oy = (O[1] - Q[q, 1]) / R; oz = (O[2] - Q[q, 2]) / R; dx = D[r, 0]; dy = D[r, 1]; dz = D[r, 2]; dy_ = dy if abs(dy) > 1e-6 else 1e-6; s0 = (2. - oy) / dy_; s1 = (-.05 - oy) / dy_
            if s0 > s1: s0, s1 = s1, s0
            A = dx * dx + dz * dz + 1e-9; C = ox * dx + oz * dz; disc = C * C - A * (ox * ox + oz * oz - Rs * Rs)
            if disc <= 0: continue
            disc = np.sqrt(disc); s0 = max(s0, 0., (-C - disc) / A); s1 = min(s1, (-C + disc) / A, Z[r, 1] / R); zn = Z[r, 0] / R
            if s0 >= s1: continue
            k = max(4, min(72, int((s1 - s0) / min(.24, .055 / (abs(dy) + 1e-6))) + 1)); ds = (s1 - s0) / k; S0 = S1 = S2 = 0.; Tr = 1.; N0 = N1 = N2 = 0.; NT = 1.
            for i in range(k):
                s = s0 + (i + .1 + .8 * J[r]) * ds; x = ox + dx * s; y = max(oy + dy * s, 0.); z = oz + dz * s; rg = np.sqrt(x * x + z * z) + 1e-6; cx = x / rg; cz = z / rg; u = rg / Rs; U = (rg - Q[q, 7] * t) * KU[2] * 3. + Q[q, 5]
                n0 = _tri(E, U, cx * 1.05 + Q[q, 5], cz * 1.05 + y * .05, 2) - .5; n1 = _tri(E, U * 1.7, cx * 2.6 + y * .1, cz * 2.6 + Q[q, 5], 1) - .5; de = (.17 + .055 * rg) * (1 + (.9 * n0 + .5 * n1) * _ss(.5, 3., rg)); v = (.92 * np.exp(-(rg / 1.25) ** 2) + .52 * (1 - _ss(.05, 1., u))) * np.exp(-(y / de) ** 1.5) * h
                v *= max(0., 1 + _ss(.04, .45, u) * (1.15 * n0 + 1.05 * n1)); v += min(3. * v, 1.) * _ss(.25, .8, u) * (.40 * n0 + .3 * n1 - .06)
                if v <= .004: continue
                c0, c1, c2, ka = _heat(M, min(v, 1.)); a = 1 - np.exp(-1.15 * ka * ds * (1 - _ss(.7, 1., u))); b = Tr * a * Q[q, 8]; k0 = b * c0; k1 = b * c1; k2 = b * c2; S0 += k0; S1 += k1; S2 += k2; Tr *= np.exp(-1.15 * ka * ds * _ss(.26, .72, v)); l = k0 + k1 + k2; ew += l; ez += l * s * R
                if s < zn: N0 = S0; N1 = S1; N2 = S2; NT = Tr
            for a, (k0, k1, k2, kt) in enumerate(((N0, N1, N2, NT), (S0, S1, S2, Tr))): v = o[r, a, 3]; o[r, a, 0] += k0; o[r, a, 1] += k1; o[r, a, 2] += k2; o[r, a, 3] = v * kt
        if ew > 0: zm[r] = ez / ew
    return o, zm
# ================================================================== set-up
def _setup(N, t, mode, ground_y, vacuum, brightness, length, width, turbulence, shocks, splash):
    """Rows for the two marchers."""
    K = KIND['vacuum' if vacuum else mode]; Q, G = [], []
    for i, (p, d, r, h, *_) in enumerate(N):
        d = g.norm(np.asarray(d, float)); p = np.asarray(p, float); h = float(np.clip(h, 0., 1.2)); F = g.frame(d); a = t * 23. + i * 5.1; on = V.smooth(h, .02, .16); hg = 1e6
        fl = 1 + (.035 * np.sin(2.1 * a) + .028 * np.sin(4.1 * a + 1.) + .018 * np.sin(6.3 * a + 2.)) * turbulence; fb = 1 + (.040 * np.sin(2.3 * a + .7) + .025 * np.sin(4.6 * a + 2.)) * turbulence          # flutter of length and light, 8 to 23 Hz (60 fps shows it without strobing)
        L = K['length'] * length * (.22 + .78 * h) * fl; b = brightness * on * fb * (.55 + .45 * h)
        if ground_y is not None and d[1] < -.2: hg = max((p[1] - ground_y) / -d[1] / r, .5)
        Q.append([*p, *d, *F[:3, 0], *F[:3, 1], r * width, (i * .37) % 1 + .1, L / width, L / width * K['core'] * (.45 + .55 * h), K['bell'], K['bell_l'], K['cone'], K['op'], K['dil'], K['shocks'] * shocks, K['turb'] * turbulence, K['flow'], hg / width, b, K['cell']])
        w = r * width * (1 + K['bell'] + K['cone'] * min(hg, L)); s = float(np.clip(1.25 * (1 - hg / max(L, 1e-3)), 0, 1)); s *= 2 - s; G.append([*(p + d * min(hg, 1e5) * r), w, s * splash, (i * .37) % 1 + .2, 3.5 + 7.5 * s, K['flow'] * r / w * .55, b])
        G[-1][1] = ground_y if ground_y is not None else -1e6
    return f32(Q).reshape(-1, 27), f32(G).reshape(-1, 9)
def fx(out, cam, nozzles, t=0., mode='hover', ground_y=None, vacuum=False, brightness=1., shutter=SHUTTER, length=1., width=1., turbulence=1., shocks=1., splash=1.):
    """Gas layer (D, Z, J) -> (radiance + transmittance, emission depth): goes into inside= of volumes.dust() / clouds(), or into over() / layer().
    mode 'hover' (belly jets) or 'cruise' (main engines); ground_y: height of the ground that the jets hit (None: they fade out in the air); vacuum: long, wide, transparent plume. The rest are multipliers."""
    Q, G = _setup(nozzles, t, mode, ground_y, vacuum, brightness, length, width, turbulence, shocks, splash); E = _eddies(round(float(Q[0, 23]) * shutter, 2)) if len(Q) else None; M = _ramp(); O = f32(cam.pos); pix = V._pix(out, cam)
    def run(D, Z, J):
        if not len(Q): o = np.zeros((len(D), 2, 4), np.float32); o[..., 3] = 1; return o, np.full(len(D), INF, np.float32)
        o, z = _jet(O, D, Z, J, Q, E, M, LIP, float(t), pix)
        if (G[:, 4] > .01).any(): u, y = _sheet(O, D, Z, J, G, E, M, float(t)); a = o[:, 1, :3].sum(1) + 1e-9; b = u[:, 1, :3].sum(1); z = np.where(b > 0, (np.minimum(z, 1e7) * a + y * b) / (a + b), z).astype(np.float32); o[..., :3] += u[..., :3] * o[..., 3:]; o[..., 3] *= u[..., 3]
        return o, z
    return run
def _smooth_cut(S, T, d):
    """Anti-aliases the edge where something solid cuts a flame, for a depth buffer that holds one sample per pixel. Radiance is averaged in a compressed scale, only along depth steps."""
    d = np.where(d > 0, d, 1e4).astype(np.float32); k = np.ones((3, 3)); e = cv2.GaussianBlur((cv2.dilate(d, k) > 1.03 * cv2.erode(d, k)).astype(np.float32), (0, 0), .6)[..., None]; q = cv2.GaussianBlur((S / (1 + S)).astype(np.float32), (0, 0), .85); return S * (1 - e) + q / np.maximum(1 - q, .02) * e, T * (1 - e) + cv2.GaussianBlur(T, (0, 0), .85)[..., None] * e
def layer(out, cam, fxs, t=0., half=None, aa=False):
    """One or several fx() -> (radiance (H,W,3), transmittance (H,W,1)). aa=True when out['depth'] is not anti-aliased (median or single sample depth, as in the race)."""
    fxs = fxs if isinstance(fxs, (list, tuple)) else [fxs]
    def run(D, Z, J):
        o = fxs[0](D, Z, J)[0]
        for q in fxs[1:]: u = q(D, Z, J)[0]; o[..., :3] = o[..., :3] * u[..., 3:] + u[..., :3]; o[..., 3] *= u[..., 3]
        return o
    S, T = V.solve(out, cam, run, t, half); return _smooth_cut(S, T, out['depth']) if aa else (S, T)
def over(out, cam, fxs, t=0., half=None, aa=False): return V.comp(out, *layer(out, cam, fxs, t, half, aa))
def hover(out, cam, nozzles, t=0., ground_y=None, half=None, **kw):
    """Picture with belly jets."""
    return over(out, cam, fx(out, cam, nozzles, t, 'hover', ground_y, **kw), t, half)
def cruise(out, cam, nozzles, t=0., vacuum=False, half=None, **kw):
    """Picture with main engines."""
    return over(out, cam, fx(out, cam, nozzles, t, 'cruise', None, vacuum, **kw), t, half)
# ================================================================== light and dust
def _meter(N, t, mode, ground_y, vacuum, kw, n=3, a=40, b=20):
    """Radiant intensity (W/sr, rgb) of the flame in n equal slices of its visible length, measured on the model itself from the side. -> per nozzle (centres (n,3), intensities (n,3), radius)"""
    o = []
    for i, nz in enumerate(N):
        one = [(*nz[:3], 0.)] * i + [nz]; Q, G = _setup(one, t, mode, ground_y, vacuum, **{**dict(brightness=1., length=1., width=1., turbulence=1., shocks=1., splash=1.), **kw}); q = Q[-1]; R = q[12]; L = float(min(q[14], q[24])); W = 1.6 * (1 + q[16] + q[18] * L); p, d, u, v = q[:3], q[3:6], q[6:9], q[9:12]
        if q[25] <= 1e-4: o.append((np.stack([p + d * R * L * (k + .5) / n for k in range(n)]), np.zeros((n, 3)), R)); continue
        x, y = np.meshgrid((np.arange(a) + .5) / a * L, ((np.arange(b) + .5) / b * 2 - 1) * W, indexing='ij'); O = p + v * R * 4e3; P = p + (d * x[..., None] + u * y[..., None]) * R; D = P - O; z = np.linalg.norm(D, axis=-1); D = f32(D / z[..., None]).reshape(-1, 3); Z = f32(np.full((len(D), 2), 1e7))
        r = _jet(f32(O), D, Z, f32(np.full(len(D), .5)), Q[-1:], _eddies(round(float(q[23]) * SHUTTER, 2)), _ramp(), LIP, float(t), 0.)[0][:, 1, :3].reshape(a, b, 3); I = r.sum(1) * (L / a) * (2 * W / b) * R * R; s = np.array_split(np.arange(a), n); o.append((np.stack([p + d * R * x[k, 0].mean() for k in s]), np.stack([I[k].sum(0) for k in s]), R))
    return o
def lights(nozzles, t=0., mode='hover', ground_y=None, vacuum=False, power=2., slices=3, **kw):
    """Point lights that match what is seen: rows (x, y, z, soft radius, r, g, b), rgb = radiant intensity, measured on the flame itself (flicker included).
    `slices` rows per nozzle plus one for the ground sheet (black without ground), the same number at every throttle. For dust(lights=), Flow(lights=), relight(). power 1 = light of the picture as displayed; a real flame core is far
    brighter than film white, hence 2 for dust and 5 for solids (lamps)."""
    o = []; Q, G = _setup(nozzles, t, mode, ground_y, vacuum, **{**dict(brightness=1., length=1., width=1., turbulence=1., shocks=1., splash=1.), **kw}) if len(nozzles) else ([], [])
    for (c, I, R), s in zip(_meter(nozzles, t, mode, ground_y, vacuum, kw, slices), G):
        d = g.norm(np.asarray(c[-1] - c[0], float)); o += [[*p, 2.5 * R, *(q * power)] for p, q in zip(c, I)]; w = float(s[3]); o.append([*(s[:3] + [0, 1.6 * w, 0] if ground_y is not None else c[-1] + d * R), 5. * w if ground_y is not None else 2.5 * R, *(np.float32([1., .42, .09]) * 5.2 * s[8] * s[4] * w * w * 9. * power)])
    return f32(o).reshape(-1, 7)
def lamps(sc, nozzles, t=0., mode='hover', ground_y=None, vacuum=False, power=5., name='jet', weight=1., slices=3, **kw):
    """Adds lights() to a render Scene as point lights: name0, name1 ... Constant number and order, so no kernel is compiled again. They sit on the axis of the flame, outside the nozzle."""
    for i, (x, y, z, _, *I) in enumerate(lights(nozzles, t, mode, ground_y, vacuum, power, slices, **kw)): sc.light(f'{name}{i}', {'type': 'point', 'position': [float(x), float(y), float(z)], 'intensity': {'type': 'rgb', 'value': [max(float(v), 1e-5) for v in I]}, 'sampling_weight': float(weight)})
def emitters(nozzles, n, ground_y=0., t0=-1e9, t1=1e9, mode='hover', stagger=.05, **kw):
    """Dust emitters for volumes.dust(): nozzles(s) -> list of n nozzles at time s. The blast reaches as far as the flame is long, then falls off."""
    at = functools.lru_cache(512)(nozzles); f = lambda i, k: lambda s: at(s)[i][k]
    return [dict(pos=f(i, 0), dir=f(i, 1), radius=f(i, 2), throttle=f(i, 3), reach=KIND[mode]['length'] * 1.6, t0=t0 + stagger * i, t1=t1, **kw) for i in range(n)]
def haze(nozzles, mode='hover', vacuum=False, gain=1.):
    """Sources for volumes.heat_haze()."""
    K = KIND['vacuum' if vacuum else mode]; return [(p, d, r * (1 + K['bell']), K['length'] * r * (.3 + .7 * h) * 1.2, gain * h) for p, d, r, h, *_ in nozzles]
