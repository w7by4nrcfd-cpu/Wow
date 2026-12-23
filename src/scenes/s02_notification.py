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
    cam = riyadh_cam(t); sc = Scene(); Y.build(sc, t, far=True, eye=cam.pos, near=False); o = Y.shoot(sc, cam, W, H, spp, depth=6, seed=int(round(t * 60)), free=True); return post.finish(Y.motion_blur(Y.finish_fog(o, cam, t=t), o, riyadh_cam, t), seed=int(round(t * 60)), **GRADE)

# ------------------------------------------------------------------ rider: stopped at the kerb, he looks up from the order towards the sky
from . import s03_transformation as T3
RIDER = dict(lean=T3.LEAN, steer=T3.STEER)
RIDER_GRADE = dict(exposure=.39, contrast=1.12, sat=1.08, split=((.86, 1., 1.20), (1.03, 1., .95)), bloom_s=.13, vignette=.24, ca=.0006, grain=.010)
def rider_cam(t):
    """Low 36 mm hero angle, creeping in; t = 0..2 s."""
    k = float(clamp(t / 2., 0., 1.)); p = np.array([.90, .52, 4.32]) * (1 - .05 * k) + [0, .02 * k, 0]; return Camera(p, (.16, 1.29 + .03 * k, 0.), 36., fstop=1.6, focus=(.05, 1., .45))
def rider_build(sc, t, near=True):
    cam = rider_cam(t); Y.build(sc, T3.T0 + t, far=False, eye=cam.pos, near=True); rider_stage(sc, t)
def rider_stage(sc, t):
    """Bike, rider and light, without the street."""
    rider_lights(sc); [sc.add_parts(q) for q in rider_parts(t)]
def rider_parts(t):
    """(bike, rider) in world space."""
    X = T3.settle(T3.parked(RIDER['lean']), steer=RIDER['steer']); look = float(T3.smooth(t, .2, 1.1)); return T3.rest(T3.hero.parts(0., steer=RIDER['steer']), X), T3.seat_rider(X, t=t, down=1., steer=RIDER['steer'], yaw=14 + 10 * look, pitch=9 - 13 * look)
def rider_lights(sc):
    """The sky fills the shaded side (T3.dusk). The crew adds four lights outside the frame: a wide low bounce for tyres, boots and belly, a tall warm strip that carries the low sun round his shoulder and the box,
    the painted horizon whose reflection runs the length of the flank, a cool edge from behind left."""
    T3.dusk(sc, 1.25); T3.silk(sc, (3.0, .5, 4.1), (0, .5, 0), 6.0, 1.1, (1.8, 1.55, 1.3), .5); T3.silk(sc, (2.5, 2.3, -2.7), (0, 1.15, 0), 1.2, 2.8, (84., 48., 21.)); T3.horizon(sc, 2.35, 1.20, -2.0, 3.6, .15, (62., 51., 35.), (.4, .34, .26)); T3.tube(sc, 2.35, .55, -1.6, 2.4, .36, (12., 10., 7.2)); T3.silk(sc, (-3.8, 2.4, -1.8), (0, 1., 0), 1.0, 2.4, (6., 6.4, 7.4))
def rider(t, W, H, spp):
    s = int(round(t * 60)); cam = rider_cam(t); o = T3.film(rider_build, rider_cam, t, W, H, spp, seed=s); v, r = rider_parts(t); im = Y.motion_blur(T3.contact(T3.plate(o, cam, T3.T0 + t), o, cam, v + r), o, lambda _: cam, t, clock=T3.T0 + t, car_shutter=1 / 24.); return post.finish(T3.window(im, 1.02, .96, .72, .36, 1.7), seed=s, **RIDER_GRADE)
SHOTS = dict(riyadh=riyadh, rider=rider)
