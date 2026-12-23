"""The cut of the film: which shot is on screen at film time t, and the events that picture and sound share.
SHOTS: (start, end, scene module, shot name, t0, speed). The shot sees its own clock  t0 + speed * (film time - start).  speed < 1 = slow motion, rendered (never by repeating frames).
Times are seconds; the grid is 1/60 s. Music runs at 120 BPM, so whole seconds are strong beats."""
from ..core.timeline import FPS, DURATION
SHOTS = [
    # 1 Hungry on Mars
    (0.00, 1.10, 's01_hungry', 'orbit', 0.0, 1.), (1.10, 2.30, 's01_hungry', 'colony', 1.4, 2.1), (2.30, 3.60, 's01_hungry', 'interior', .7, 1.), (3.60, 5.00, 's01_hungry', 'order', 0.0, 1.),
    # 2 The notification
    (5.00, 5.60, 's02_notification', 'dive', 0.0, 1.), (5.60, 7.00, 's02_notification', 'riyadh', 0.0, 1.40), (7.00, 7.90, 's02_notification', 'rider', 0.0, 1.), (7.90, 8.70, 's02_notification', 'map', 0.0, 1.),
    (8.70, 9.70, 's02_notification', 'look_up', 0.0, 1.), (9.70, 10.0, 's02_notification', 'button', 0.0, 1.),
    # 3 Transformation: one continuous shot
    (10.0, 16.0, 's03_transformation', 'main', 0.0, 1.),
    # 4 Escape Earth
    (16.0, 18.0, 's04_escape', 'liftoff', 0.0, 1.), (18.0, 19.1, 's04_escape', 'clouds', 0.0, 1.), (19.1, 20.0, 's04_escape', 'orbit', 0.0, 1.),
    # 5 Space race
    (20.0, 21.8, 's05_race', 'belt', 0.0, 1.), (21.8, 23.2, 's05_race', 'cockpit', 0.0, 1.), (23.2, 24.2, 's05_race', 'race', 0.0, 1.), (24.2, 25.4, 's05_race', 'race', 1.0, .5), (25.4, 26.8, 's05_race', 'race', 1.6, 1.), (26.8, 28.0, 's05_race', 'mars_ahead', 0.0, 1.),
    # 6 Mars landing
    (28.0, 29.2, 's06_landing', 'entry', 0.0, 1.), (29.2, 31.8, 's06_landing', 'landing', 0.0, 1.), (31.8, 33.0, 's06_landing', 'walk', 0.0, 1.),
    # 7 Delivery
    (33.0, 33.9, 's07_delivery', 'airlock', 0.0, 1.), (33.9, 34.8, 's07_delivery', 'handover', 0.0, 1.), (34.8, 35.4, 's07_delivery', 'burger', 0.0, 1.), (35.4, 36.4, 's07_delivery', 'phone', 0.0, 1.), (36.4, 37.0, 's07_delivery', 'thumbs_up', 0.0, 1.),
    # 8 Brand
    (37.0, 40.0, 's08_brand', 'brand', 0.0, 1.)]
def at(t):
    """film time -> (scene module, shot, shot time)"""
    for a, b, m, n, t0, k in SHOTS:
        if a - 1e-9 <= t < b - 1e-9: return m, n, t0 + k * (t - a)
    a, b, m, n, t0, k = SHOTS[-1]; return m, n, t0 + k * (min(t, DURATION) - a)
def frame(i): return at(i / FPS)
# Moments that picture and sound must hit together (film time)
S3 = 10.; LOCKS = dict(LAND=S3 + .92, WHEEL=S3 + 2.19, SPAN1=S3 + 2.81, SPAN2=S3 + 3.18, TIP=S3 + 3.68, NOSE=S3 + 4.28, CANOPY=S3 + 4.54, HULL=S3 + 4.91)      # same moments as LOCKS in s03_transformation.py
EVENTS = dict(fridge_open=2.35, growl=2.95, tap1=3.95, tap2=4.30, order=4.70, notify=7.35, map_pin=8.10, destination=8.35, silence=8.70, visor=9.50, button=9.82, **LOCKS, power=S3 + 5.3, launch=16.0, cloud_in=18.0, cloud_out=19.1, vacuum=19.6,
    rock1=20.55, rock2=21.25, boost_press=22.95, boost=23.2, slow_in=24.2, slow_out=25.4, overtake=25.55, entry=28.0, gear=28.95, retro=29.3, touchdown=30.95, cutoff=31.2, canopy_open=31.75, step1=32.15, step2=32.55, step3=32.92,
    airlock=33.05, handover=34.25, reveal=34.85, text=35.55, thumb=36.55, wipe=37.0, logo=37.75, tagline=38.45)
def check():
    assert abs(SHOTS[0][0]) < 1e-9 and SHOTS[-1][1] == DURATION and all(abs(p[1] - q[0]) < 1e-9 for p, q in zip(SHOTS, SHOTS[1:])), 'the cut has a hole or an overlap'
    assert all(abs(x * FPS - round(x * FPS)) < 1e-6 for s in SHOTS for x in s[:2]), 'a cut is not on a frame boundary'
check()
