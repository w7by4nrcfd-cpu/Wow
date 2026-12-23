"""Scene 1 (0-5 s) 'Hungry': the colony on Mars, and the astronaut in front of his empty refrigerator."""
import numpy as np
from ..core import geo as g
from ..core.timeline import smooth, smoother, lerp, rng

# ================================================================== shot 'colony': the opening dive ends over the settlement
COLONY_END = 4.                                                                   # s, the camera settles here; render the poster with t = 4
COLONY_CAM = dict(pos=(-34., 30., -46.), look=(.4, 1.2, 26.), focal=30.)
def colony_cam(t):
    """Descends along the view axis from about 260 m up (t = 0), easing out into the final pose at COLONY_END."""
    from ..rendering.render import Camera
    p, q = np.array(COLONY_CAM['pos']), np.array(COLONY_CAM['look']); k = 1 - smoother(t, -1.2, COLONY_END); d = g.norm(p - q); u = max(COLONY_END - t, 0.); c = Camera(p + (d * np.array([.75, 1.9, .75])) * 420 * k ** 1.7 + d * .35 * u, q + np.array([10., 0, 30.]) * k, COLONY_CAM['focal']); c.wide = True; return c          # wide: mars.build keeps one uncut landscape for the whole move
def colony_bluff():
    """Foreground bluff in the lower right corner; fixed in the world, laid out from the final camera."""
    from ..environments import mars
    p, q = np.array(COLONY_CAM['pos']), np.array(COLONY_CAM['look']); return mars.Bluff(p, np.degrees(np.arctan2(q[0] - p[0], q[2] - p[2])), y=16.4, a0=13.1, slope=1.2, flats=[(*COLONY_MAN, 1.15)])
COLONY_MAN = (16.1, 4.0)                                                          # bluff coordinates: a sunlit knoll at the brink
def colony_pose(pose, t, root, **k):
    """Relaxed lookout: weight on the right leg, left boot up on a stone, left forearm on the thigh, right hand on the hip."""
    from ..characters import human as H
    br = np.sin(t * 2 * np.pi / 4.2); sw = np.sin(t * .8 + .5); r = H.Rig(root); r.root_to((-.050 - .004 * sw, .868, -.045), yaw=-5, pitch=3, roll=4.5); r.spine(lean=11 - .9 * br, side=-5., twist=9); r.plant('R', (-.115, 0, -.05), yaw=-20); r.plant('L', (.140, .27, .33), yaw=12)
    knee = r.p('L Calf'); r.arm('L', knee + [.015, .115, -.085], pole=r.p('L UpperArm') + [.55, -.45, -.55], clav=(4, 5)); r.hand('L', (-.25, -.35, .9), (.35, .9, .25)); r.fingers('L', (14, 16, 20, 24, 28), spread=4)
    r.arm('R', r.p('Pelvis') + [-.225, .085, .010], pole=r.p('R UpperArm') + [-.80, -.35, -.30], clav=(-3, 3)); r.hand('R', (.55, -.55, .62), (-.75, .1, .65)); r.fingers('R', (24, 34, 36, 38, 40), spread=3); r.head(yaw=6 + .8 * sw, pitch=8, roll=2.); return r
def colony_crew(t, B):
    """EVA crew member at the brink, looking down at the base. -> (parts, foot stone)"""
    from ..characters import astronaut; from ..environments import mars
    P = B.point(*COLONY_MAN); f = g.norm(np.array([-1., 0, 27.]) - P * [1, 0, 1]); X = g.T(*P) @ g.R('y', np.degrees(np.arctan2(f[0], f[2])) + 34); keep, astronaut.rig = astronaut.rig, colony_pose          # parts() poses through this module function
    try: ps = astronaut.parts('stand', t, 'eva', root=X)
    finally: astronaut.rig = keep
    i = 5; m = mars._rocklib()[i][1]; k = .86; h = m.V[:, 1].max(); return [(mars._lod(q, 230) if len(q.F) > 30000 and q.UV is not None else q, a) for q, a in ps], (m.tf(X @ g.T(.13, -.10, .40) @ g.R('y', 40) @ g.S(k, .375 / h, k)), mars._rockmat(i))          # about 160 px tall: 8 mm detail is enough
def colony_rover(t):
    """Second rover coming home on the wheel track at 3 m/s: 4x4 matrix, heading, dust centres."""
    from ..environments import mars
    T = mars._marks()[0][0]; s = 39. - 3. * (t - COLONY_END); P = lambda s: np.array([np.interp(s, T[:, 4], T[:, k]) for k in (0, 1, 2, 3)]); x, z, tx, tz = P(s); h = -np.array([tx, tz]); h /= np.linalg.norm(h); L = np.array([h[1], -h[0]]); y = mars.height(np.array([x + 1.6 * h[0], x - 1.6 * h[0], x + 1.6 * L[0], x - 1.6 * L[0]]), np.array([z + 1.6 * h[1], z - 1.6 * h[1], z + 1.6 * L[1], z - 1.6 * L[1]]))
    M = g.T(x, y.mean() + 2.21, z) @ g.R('y', np.degrees(np.arctan2(h[0], h[1]))) @ g.R('x', -np.degrees(np.arctan2(y[0] - y[1], 3.2))) @ g.R('z', np.degrees(np.arctan2(y[2] - y[3], 3.2)))
    r = rng('colony_dust'); n = 64; age = (np.arange(n) + (3. * t / .34) % 1) * .34; q = np.array([P(s + 1.8 + a)[:2] for a in age]); k = age / age.max(); C = np.c_[q[:, 0], mars.height(q[:, 0], q[:, 1]) + .30 + 1.5 * k ** .8, q[:, 1]] + np.c_[1.1 * k, 0 * k, -2.2 * k] + r.normal(0, .35, (n, 3)) * [1, .35, 1]; return M, np.array([h[0], 0, h[1]]), (C, .55 + 1.5 * k ** .7, .95 * (1 - k) ** 1.3 * np.minimum(age / .7, 1))
def colony_rover_lights(S, M, t):
    """Tail lamps, side markers and a slow amber roof beacon, in rover space."""
    from ..environments import mars
    o = [(g.cyl(.10, .16, .03, 20).move(0, 1.62, -.9), np.array([60., 27., 5.]) * (.25 + .75 * max(np.cos(t * 4.4), 0) ** 6))]
    for q in (-1, 1): o += [(g.box(.34, .09, .06, .02).move(q * 1.05, -.62, -3.12), (26., 1.6, .6))] + [(g.box(.05, .06, .16, .015).move(q * 1.50, -.70, z), (20., 9., 1.8)) for z in (-1.9, -.6)]
    S.add(*mars.glows(o), M)
def colony_shot(t, W, H, spp):
    from ..environments import mars; from ..rendering.render import Scene, render; from ..postprocessing import post
    mars.set_look(**mars.LOOK_DUSK); cam = colony_cam(t); S = Scene(); mars.build(S, t, cam=colony_cam(COLONY_END)); B = colony_bluff(); mars.bluff(S, B, clear=[COLONY_MAN]); mars.hill(S, B); man, stone = colony_crew(t, B); S.add_parts(man); S.add(*stone); M, h, dust = colony_rover(t); mars.rover(S, M, 'mars_rover2', far=True); colony_rover_lights(S, M, t); S.extra['env']['sampling_weight'] = 12.
    ms = S.build(); S.items.clear(); S.extra.clear(); [f.cache_clear() for f in (mars.dusted, mars._mats, mars._sevmat, mars._env)]; mars._trim()
    im = colony_finish(render(ms, cam, W, H, spp, 6, volpath=True, dn=False), ms, cam, t, h, M, dust, aa=int(np.clip(spp // 3, 2, 8)), man=B.point(*COLONY_MAN)); mars.set_look(); return im
def colony_denoise(fn, o, T=560, m=48):
    """OIDN in overlapping strips with feathered joins (a full 1080x1920 frame needs 2 GB more)."""
    H = len(o['raw']); n = max(1, round(H / T)); e = np.linspace(0, H, n + 1).astype(int); acc = np.zeros_like(o['raw']); w = np.zeros((H, 1, 1), np.float32)
    for a, b in zip(e[:-1], e[1:]): a_, b_ = max(a - m, 0), min(b + m, H); y = np.arange(a_, b_); k = np.minimum(1 if a_ == 0 else (y - a_ + .5) / (2 * m), 1 if b_ == H else (b_ - y - .5) / (2 * m)); k = np.broadcast_to(np.clip(k, 0, 1), y.shape).astype(np.float32)[:, None, None]; acc[a_:b_] += k * fn(*(np.ascontiguousarray(o[q][a_:b_]) for q in ('raw', 'alb', 'nrm'))); w[a_:b_] += k
    return acc / w
def colony_rim(p):
    """Thin sun edge for the lookout at p: a narrow warm spot behind his left shoulder, the side of the sun. Its range ends at his boots, so the rock stays as it is."""
    a, e = np.radians(66), np.radians(30); d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); return np.asarray(p, float) + [0, 1.25, 0] + d * 3.2, -d, np.cos(np.radians(12)), np.cos(np.radians(22)), np.array([1., .80, .56]) * 900., 4.3
def colony_finish(out, ms, cam, t, h, M, dust, aa=6, man=None, **grade):
    """Light and air: practical lamps and headlights (added before the denoiser), aerial haze, wheel dust, sun shafts, grade."""
    from ..environments import mars; from ..rendering.render import denoise; from ..postprocessing import post
    side = np.array([h[2], 0, -h[0]]); hd = [(M[:3, 3] + h * 2.9 + side * q + [0, -.9, 0], g.norm(h + [0, -.30, 0]), np.cos(np.radians(4)), np.cos(np.radians(30)), np.array([1., .90, .72]) * 95., 11.) for q in (-.8, .8)]
    o = dict(out, raw=mars.relight(out['raw'], out, cam, ms, mars.lamps(t) + hd + ([colony_rim(man)] if man is not None else []), t, gain=mars.LAMP_DUSK, aa=aa)); x = colony_denoise(denoise, o)
    x = mars.finish_fog(out, cam, t, rgb=x, **mars.HAZE_DUSK); x = mars.puffs(x, out, cam, *dust, t=t); x = mars.shafts(x, out, cam, ms, t, sigma=1 / 1200.); return post.finish(mars.open_shadows(x, **mars.SHADOW_DUSK), seed=int(t * 60), **{**mars.GRADE_DUSK, **grade})

# ================================================================== shot 'interior': the astronaut and the empty refrigerator
def interior_cam(t):
    """40 mm, inside the refrigerator, looking out between its walls. `near` is a clip plane: the camera sits behind the back wall, which still bounces light. Slow push-in. Clip and focus distance are constants, because they are compiled into the kernel (11-18 s per change)."""
    from ..rendering.render import Camera
    class Wild(Camera):
        near = .955
        def dict(s, W, H): d = super().dict(W, H); d['near_clip'] = s.near; d['focus_distance'] = 1.685; return d
    k = smoother(t, -.6, 3.4); p = np.array([.020, 1.560, -1.487]) + np.array([-.002, .002, .042]) * k + .0010 * np.array([np.sin(t * 1.9), np.sin(t * 2.6 + 1), 0]); c = Wild(p, np.array([.006, 1.434, .45]) + np.array([-.002, -.0115, 0]) * k, 46, fstop=8., focus=(.03, 1.55, .22)); return c
PACKET = (.060, -.235)                                                            # noodle packet on the shelf (x, z)
def interior_man(t):
    """-> (astronaut parts, door opening 0..1). The door is still settling after the swing and carries the hand with it. Head and eyes are on the packet."""
    from ..environments import interior as I; from ..characters import astronaut as A
    a = .80 + .035 * np.exp(-t * 2.2) * np.cos(t * 7.); root = g.T(-.01, 0, .66) @ g.R('y', 180); inv = np.linalg.inv(root); look = (inv @ np.r_[PACKET[0], I.SHELVES[-1] + .05, PACKET[1], 1])[:3]
    return A.parts('door', t + .9, mood='letdown', head_roll=-7., head_pitch=19., head_yaw=-1., root=root, door=inv @ I.door_tf(a), look=look, glint=((.10, 1.60, -.56), interior_cam(t).pos, .8)), a
def interior_scene(t, light=.088, view=.95, lamp=.060, key=2., kick=.30):
    """-> (Scene, astronaut parts, camera). The refrigerator is the key light: `lamp` = its lamps, `key` = the glowing rear wall behind the clip plane (soft, 5500-6500 K, cut off sideways by the opening itself).
    The habitat is only rim and background: `light` = its lamps, `view` = window picture, `kick` = warm rim from the window side."""
    from ..environments import interior as I, food as F; from ..rendering.render import Scene
    ps, a = interior_man(t); S = Scene(); S.add_parts(ps)
    I.build_cut(S, a, light, lamp, view=.34 * (I.mars_view() / .34) ** 1.3, view_at=(.372, .50, 1.30, 1.33, 5.4), view_gain=view); S.add_parts(F.noodle_packet(), g.T(PACKET[0], I.SHELVES[-1] + .0014, PACKET[1]) @ g.R('y', 128))
    S.softbox((1.22, 2.15, 2.90), (0, 1.50, .6), .36, .95, tuple(np.array([56, 43, 33]) * kick), 'rim'); S.softbox((.0, 1.47, -.575), (.0, 1.42, .6), .42, .70, tuple(np.array([3.2, 3.75, 4.25]) * key), 'key')
    return S, ps, interior_cam(t)
WEIGHTS = {'key': 6., 'rim': 1.5}                                                 # share of the light samples; meshes with an emitter get 1, tiny ones 0 (they are still seen directly)
def interior_build(S):
    """Compile, then spend the light samples where the light comes from (same picture, less noise)."""
    import mitsuba as mi; ms = S.build(); p = mi.traverse(ms)
    for k in p.keys():
        if k.endswith('.emitter.sampling_weight'):
            n = k.split('.')[0]; sh = next(x for x in ms.shapes() if x.id() == n); p[k] = WEIGHTS.get(n, .5 + min(2., 6. * float(np.sqrt(sh.surface_area()[0]))) if sh.surface_area()[0] > .01 else 0.)
    p.update(); return ms
def interior_hdr(t, W, H, spp, depth=5, **k):
    """Linear frame after denoising and skin diffusion. Depth 5 with early roulette: the dark liner leaves nothing for longer paths."""
    from ..characters import human as HU; from ..rendering import render as R; import time; from ..rendering.render import mi
    S, ps, cam = interior_scene(t, **k); ms = interior_build(S); lock = R.slot(); t0 = time.time(); sen = R.sensor(cam.dict(W, H)); n = max(1, int(round(R.CAP // (W * H)))); acc, done = 0., 0
    while done < spp: c = min(n, spp - done); acc = acc + np.nan_to_num(R.sample(ms, sen, c, 7919 + done, depth, rr=2), posinf=0, neginf=0) * c; done += c
    lock.close(); im = acc / spp; raw = im[..., :3]; raw = raw * np.minimum(1, 40. / np.maximum(raw.max(-1, keepdims=True), 1e-6)); o = dict(raw=raw, alb=im[..., 3:6], nrm=im[..., 6:9]); o['rgb'] = R.denoise(raw, o['alb'], o['nrm']); print(f'interior {W}x{H} {spp}spp {time.time() - t0:.1f}s', flush=True)
    d = im[..., 9]; o['depth'] = np.where(d > 0, d + cam.near / (cam.rays(W, H) @ cam.f), 0); return HU.sss(o, ps, cam)
INTERIOR_GRADE = dict(exposure=.30, vignette=.20, k=0, ca=0, bloom_t=1.4, bloom_s=.08, contrast=1.10, temp=-.10, sat=1.08, split=((.95, 1., 1.07), (1.02, 1., .97)), grain=.008, sharpen=.18)
def interior_shot(t, W, H, spp):
    from ..postprocessing import post; return post.finish(interior_hdr(t, W, H, spp)['rgb'], seed=int(t * 60), **INTERIOR_GRADE)

SHOTS = {}
SHOTS['colony'] = colony_shot
SHOTS['interior'] = interior_shot
