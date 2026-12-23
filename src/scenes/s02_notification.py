"""Scene 2 (5-10 s): Riyadh at sunset. SHOTS[name](t, W, H, spp) -> display-referred image, t = seconds inside the shot.
riyadh: 2 s FPV-drone flight between the boulevard towers towards Kingdom Centre, banking and diving to the road."""
import numpy as np
from scipy.interpolate import CubicSpline
from ..core.timeline import clamp
from ..environments import riyadh as Y
from ..postprocessing import post
from ..rendering.render import Scene, Camera

# ------------------------------------------------------------------ riyadh: flight path keys (s | x y z | look x y z | focal | roll deg)
_KEYS = np.array([(0., -5., 106., 34., -4., 96., -452., 21.5, 3.), (.5, -4., 101., -3., -8., 108., -452., 21.8, .5), (1., 0., 90., -42., -9., 118., -452., 22., -2.3), (1.5, 6., 65., -78., -8., 116., -452., 21., -3.), (2., 11., 33., -112., -6., 108., -452., 20., 1.)])
_PATH = CubicSpline(_KEYS[:, 0], _KEYS[:, 1:], bc_type='natural')
def riyadh_cam(t):
    """Drone camera at t in 0..2 s: smooth position, aim, zoom and bank, plus a few centimetres of airframe drift."""
    t = float(clamp(t, 0., 2.)); q = _PATH(t); w = np.array([.05 * np.sin(5.1 * t + .4), .04 * np.sin(6.7 * t), 0.]); return Camera(q[:3] + w, q[3:6] + w * 14, float(q[6]), roll=float(q[7] + .25 * np.sin(4.3 * t + 1.)))
GRADE = dict(exposure=.32, contrast=1.07, sat=1.08, split=((.78, 1., 1.30), (1.04, 1., .93)), bloom_s=.13, vignette=.26, ca=.0006, grain=.010)
def riyadh(t, W, H, spp):
    cam = riyadh_cam(t); sc = Scene(); Y.build(sc, t, far=True, eye=cam.pos, near=False); Y.courier(sc, t); o = Y.shoot(sc, cam, W, H, spp, depth=6, seed=int(round(t * 60)), free=True); return post.finish(Y.motion_blur(Y.finish_fog(o, cam, t=t, courier=t), o, riyadh_cam, t, courier=t), seed=int(round(t * 60)), **GRADE)

# ------------------------------------------------------------------ rider: stopped at the kerb, he looks up from the order towards the sky
from . import s03_transformation as T3
RIDER = dict(lean=T3.LEAN, steer=T3.STEER)
RIDER_GRADE = dict(exposure=.39, contrast=1.12, sat=1.08, split=((.86, 1., 1.20), (1.03, 1., .95)), bloom_s=.13, vignette=.24, ca=.0006, grain=.010, sharpen=.08)
def rider_cam(t):
    """Low 36 mm hero angle, creeping in; t = 0..2 s."""
    k = float(clamp(t / 2., 0., 1.)); p = np.array([.90, .35, 4.16]) * (1 - .05 * k) + [0, .03 * k, 0]; return Camera(p, (.13, 1.36 + .02 * k, 0.), 36., fstop=1.6, focus=(.05, 1., .45))
def rider_build(sc, t, near=True):
    cam = rider_cam(t); Y.build(sc, T3.T0 + t, far=False, eye=cam.pos, near=True); rider_stage(sc, t)
def rider_stage(sc, t):
    """Bike, rider and light, without the street."""
    rider_lights(sc); [sc.add_parts(q) for q in rider_parts(t)]
def rider_parts(t):
    """(bike, rider) in world space."""
    X = T3.settle(T3.parked(RIDER['lean']), steer=RIDER['steer']); look = float(T3.smooth(t, .2, 1.1)); return T3.rest(T3.hero.parts(0., steer=RIDER['steer']), X), T3.seat_rider(X, t=t, down=1., steer=RIDER['steer'], yaw=14 + 10 * look, pitch=9 - 13 * look)
def rider_lights(sc):
    """Product light: the low sun behind right is the key. A hot narrow strip outside the frame carries it round box, shoulders, helmet and tank; the painted horizon draws one long soft line along tank and fairing;
    the dusk sky (T3.dusk) fills the near side a stop lower than the rim, a wide low bounce keeps tyres, boots and engine readable, a cool edge from behind left separates him from the facade."""
    T3.dusk(sc, .35); T3.silk(sc, (3.0, .45, 4.1), (0, .5, 0), 6.0, .9, (1.3, 1.15, 1.0), .5); T3.silk(sc, (2.35, 2.3, -4.2), (0, 1.15, -.2), .48, 4.2, (620., 290., 98.)); T3.horizon(sc, 2.35, 1.08, -.75, 5.4, .14, (125., 98., 62.), (.5, .41, .30)); T3.tube(sc, 2.35, .55, -1.6, 2.4, .36, (15., 12.4, 9.)); T3.silk(sc, (-3.8, 2.4, -1.8), (0, 1., 0), 1.0, 2.4, (9., 9.8, 11.5))
def rider(t, W, H, spp):
    s = int(round(t * 60)); cam = rider_cam(t); o = T3.film(rider_build, rider_cam, t, W, H, spp, seed=s); v, r = rider_parts(t); im = Y.motion_blur(T3.contact(T3.cast(T3.plate(o, cam, T3.T0 + t, flare=.004, fill=.45, body=.77, sheen=6.5), o, cam, v + r, .45), o, cam, v + r), o, lambda _: cam, t, clock=T3.T0 + t, car_shutter=1 / 24.); return post.finish(T3.window(im, 1.02, .96, .72, .36, 1.7), seed=s, **RIDER_GRADE)
SHOTS = dict(riyadh=riyadh, rider=rider)
