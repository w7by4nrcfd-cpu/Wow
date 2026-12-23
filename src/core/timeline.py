"""Master timeline. Everything is a pure function of time t (seconds); any frame renders standalone."""
import numpy as np
FPS, DURATION, SEED = 60, 40.0, 20250
SCENES = {'s01_hungry': (0, 5), 's02_notification': (5, 10), 's03_transformation': (10, 16), 's04_escape_earth': (16, 20), 's05_space_race': (20, 28), 's06_mars_landing': (28, 33), 's07_delivery': (33, 37), 's08_brand': (37, 40)}
def scene_at(t): return next(k for k, (a, b) in SCENES.items() if a <= t < b or (t >= DURATION and b == DURATION))
def clamp(x, a=0., b=1.): return np.minimum(np.maximum(x, a), b)
def ramp(t, a, b): return clamp((t - a) / (b - a))
def smooth(t, a=0., b=1.): x = ramp(t, a, b); return x * x * (3 - 2 * x)
def smoother(t, a=0., b=1.): x = ramp(t, a, b); return x ** 3 * (x * (x * 6 - 15) + 10)
def mech(t, a, b, over=.04):
    """Servo-driven part: fast start, hard stop, tiny damped overshoot."""
    x = ramp(t, a, b); return x + over * np.sin(np.pi * 2 * x) * (1 - x) if over == 0 else 1 - (1 - x) ** 3 * np.cos(x * np.pi * .5) - over * np.sin(np.pi * x) * np.sin(np.pi * 3 * x) * (1 - x) 
def lerp(a, b, x): return np.asarray(a) * (1 - x) + np.asarray(b) * x
def rng(tag=''): import zlib; return np.random.default_rng(SEED + zlib.crc32(tag.encode()))
