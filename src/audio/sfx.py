"""Sound effects of the film, all synthesised. Each function returns a mono or stereo array; track() places them on the cut."""
from .synth import *
from ..animation.edit import EVENTS as E, SHOTS
# ------------------------------------------------------------------ building blocks
def whoosh(d, lo=200, hi=3000, peak=.55, tag=0, q=1.1):
    x = sweep(noise(d, (tag, 'wh'), -2), band(L((0, lo), (d * peak, hi), (d, lo * 1.2)), q)); t = T(d) / d; e = np.where(t < peak, (t / peak) ** 2.2, np.clip((1 - t) / (1 - peak), 0, 1) ** 1.6); return x[:len(e)] * e
def rumble(d, lo=22, hi=180, tag=0): x = filt(noise(d, (tag, 'ru'), -5), lo, hi); return x * (1 + .35 * filt(noise(d, (tag, 'rm'), 0), None, 7) * 20)
def hiss(d, fc=5200, tag=0, tau=.12): return filt(noise(d, (tag, 'hs'), 1), fc * .35, min(fc * 2.4, 20000)) * decay(d, tau, .004)
def hydraulic(d, up=True, tag=0):
    """Pump whine that climbs under load, fluid noise and a pressure release at the end."""
    f = curve(d, [(0, 90 if up else 170), (d * .8, 210 if up else 80), (d, 190 if up else 70)], 'exp'); x = osc(f, shape='saw') * .5 + osc(f * 2.02) * .35 + osc(f * 5.98) * .12; x = sweep(x, lowpass(L((0, 700), (d * .7, 2600), (d, 900)))) * adsr(d, .03, .06); n = filt(noise(d, (tag, 'hy')), 1200, 6500) * .10 * adsr(d, .05, .05); o = np.zeros(int((d + .35) * SR)); o[:len(x)] += x[:len(o)] + n; h = hiss(.35, 6000, tag, .07) * .35; i = int(d * SR); o[i:i + len(h)] += h[:len(o) - i]; return o
def servo(d, f0=420, f1=980, tag=0):
    f = curve(d, [(0, f0), (d * .25, f1), (d * .85, f1 * 1.03), (d, f0 * .8)], 'exp') * (1 + .012 * osc(31, d)); return filt(osc(f, shape='square') * .4 + osc(f * 3.01) * .25 + noise(d, tag) * .05, 300, 7000) * adsr(d, .015, .04)
def lock(f0=110, tag=0, big=1.):
    """Heavy latch: two metal contacts a few ms apart over a body thump."""
    o = np.zeros(int(1.3 * SR)); a = metal(1.2, f0, (tag, 1), ring=.30 * big, bright=1.1); b = metal(.8, f0 * 2.7, (tag, 2), n=9, ring=.12); o[:len(a)] += a * .55; i = int(.028 * SR); o[i:i + len(b)] += b * .4; th = thud(1., 170, 44 / big ** .5, .16 * big, .3, tag); o[:len(th)] += th * .9 * big; return sat(o, 1.6)
def boom(d=2.4, f0=95, f1=27, tag=0): x = thud(d, f0, f1, d * .28, .1, tag); n = filt(noise(d, (tag, 'bo'), -4), 30, 420) * decay(d, d * .16, .003) * .45; return sat(x + n, 1.8)
def jet(d, thr, tag=0, size=1.):
    """Rocket / turbine: roaring noise whose colour follows the throttle, crackle, and a turbine whine. thr = [(t, 0..1)]."""
    k = curve(d, thr); n = noise(d, (tag, 'je'), -3.2); f = lambda t: 160 + 1500 * np.interp(t, *np.array(thr, float).T); x = sweep(n, lambda q, t: (1 / (1 + (q / f(t)) ** 2)) * (q > 24)); cr = noise(d, (tag, 'ck')); cr = np.where(np.abs(cr) > 3.1, cr, 0); cr = filt(cr, 300, 4000) * 2.2; w = 620 + 1500 * k ** .8; wh = (osc(w) * .5 + osc(w * 1.503) * .3 + osc(w * 2.71) * .15) * (1 + .3 * osc(47, d)); y = x * 1.6 + cr * k * .5 + wh * .055 * (.4 + k); lo = filt(noise(d, (tag, 'lo'), -5), 24, 95) * .55 * size; return sat((y + lo) * k ** 1.2, 1.2)
def beep(f, d=.09, a=.004): t = T(d); return (np.sin(TAU * f * t) + .25 * np.sin(TAU * 2 * f * t)) * np.minimum(1, t / a) * np.exp(-t / (d * .35))
def chime(fs, gap=.085, d=.9):
    """Soft glass notification."""
    o = np.zeros(int((d + gap * len(fs)) * SR))
    for i, f in enumerate(fs): x = modal(d, [f, f * 2.0, f * 3.01, f * 5.43], [1, .32, .12, .05], [.26, .16, .09, .04], i) * np.minimum(1, T(d) / .002); j = int(i * gap * SR); o[j:j + len(x)] += x * (.85 + .15 * i)
    return o
def growl():
    """Stomach: slow bubbling formants, comic but organic."""
    d = 1.15; f = curve(d, [(0, 62), (.25, 88), (.5, 58), (.72, 104), (.95, 70), (d, 48)], 'exp'); r = 11 + 6 * osc(1.7, d); g = np.clip(osc(r) + .25, 0, None) ** 1.5; src = osc(f, shape='saw') * (.35 + g) + noise(d, 'gr', -4) * .35 * g
    x = sweep(src, lambda q, t: band(L((0, 210), (.3, 420), (.55, 240), (.75, 620), (1.15, 180)), .55)(q, t) + .5 * band(L((0, 700), (.3, 1150), (.6, 800), (.8, 1500), (1.15, 600)), .35)(q, t)); e = curve(d, [(0, 0), (.08, .7), (.3, 1), (.45, .35), (.7, 1), (.95, .5), (d, 0)]); return sat(x / x.std() * .25 * e, 1.5)
def step(tag=0, metal_=.0):
    """Boot on sandy ground: compression thump, grains, buckle."""
    d = .42; x = thud(d, 95, 52, .05, .05, tag) * .7 + filt(noise(d, (tag, 's1')), 900, 5200) * curve(d, [(0, 0), (.012, 1), (.07, .25), (.13, .5), (.3, .04), (d, 0)]) * .22; return x + metal(d, 900, (tag, 'b'), 7, ring=.05) * (.05 + metal_)
def cloth(d=.35, tag=0): return filt(noise(d, (tag, 'cl')), 700, 5200) * adsr(d, .05, .2) * (1 + .8 * filt(noise(d, (tag, 'c2')), None, 25) * 12) * .5
def wind(d, tag=0, lo=180, hi=1100): x = noise(d, (tag, 'wi'), -3); m = lambda t: 380 + 240 * np.sin(1.3 * t + 1) + 120 * np.sin(3.1 * t); return sweep(x, lambda q, t: band(m, 1.2)(q, t))
def spark(d=.5, tag=0): r = rng((tag, 'sp')); x = noise(d, (tag, 'sn')) * (r.random(int(round(d * SR))) > .985); return filt(x, 2500, 15000) * decay(d, d * .35) * 2.2
def pass_by(d=1.2, tag=0, fc=500, r=6., v=70., side=1): return doppler(filt(noise(d, (tag, 'pb'), -3), 40, fc * 5) * .8 + osc(fc * .22, d, 'saw') * .12, lambda t: np.stack([side * r * np.ones_like(t) * .6, 0 * t + 1, (t - d / 2) * v], 1))
def engine_bike(d, rpm, tag=0):
    """Two-cylinder motorcycle: firing pulses through an exhaust resonance."""
    f = curve(d, rpm) / 60; p = np.cumsum(f) / SR; a = np.exp(-((p % 1)) * 9) + .8 * np.exp(-((p + .42) % 1) * 9); x = filt(a - a.mean(), 45, 2600) + noise(d, (tag, 'eb'), -2) * .06 * a; h = np.exp(-T(.05) / .011) * np.sin(TAU * 118 * T(.05)) + .5 * np.exp(-T(.05) / .006) * np.sin(TAU * 320 * T(.05)); y = sg.fftconvolve(x, h)[:len(x)]; return sat(y / np.abs(y).max() * .9, 1.6)
# ------------------------------------------------------------------ the film
def track():
    S = Track(); P = S.put; R = reverb
    # 1 Mars, the colony, the fridge
    P(0., boom(3.2, 70, 25, 'open'), -7); P(0., wide(rumble(2.4, 24, 110, 'o') * adsr(2.4, .1, 1.2), 'o'), -22); P(.0, R(whoosh(1.5, 90, 1500, .78, 'dive0'), 'space', .4), -13); P(1.0, R(wide(whoosh(1.45, 160, 2600, .45, 'dive1'), 'd1'), 'canyon', .3), -11); P(1.05, wide(wind(1.6, 'mars') * adsr(1.6, .2, .5), 'mw'), -19)
    d = E['tap1'] + 1.2 - 2.3; hum = (osc(50, d) + .6 * osc(100, d) + .25 * osc(200, d)) * .5 + filt(noise(d, 'air', -2), 200, 3000) * .12; P(2.28, wide(hum * adsr(d, .04, .3), 'hum'), -29)
    P(2.3, R(add(filt(noise(.18, 'suck'), 400, 5000) * decay(.18, .03), thud(.18, 140, 70, .03, .1, 'seal') * .8), 'room', .3), -13); P(E['fridge_open'], R(stereo(metal(.6, 520, 'bottles', 10, ring=.10) * .3, .5), 'room', .3), -20); P(2.42, R(cloth(.3, 1), 'room', .2), -24)
    P(E['growl'] - .1, R(growl(), 'room', .22), -7)
    for i, k in enumerate(('tap1', 'tap2')): P(E[k], R(beep(1250 + 220 * i, .07) + thud(.07, 300, 200, .01) * .4, 'room', .2), -20, .1)
    P(4.05, R(whoosh(.28, 900, 5200, .5, 'ui1'), 'room', .1), -27); P(E['order'], R(chime([880., 1318.5], .07), 'room', .3), -14); P(E['order'] - .015, thud(.12, 260, 120, .02, .3, 'tap'), -17)
    # 2 Riyadh
    P(4.72, R(wide(whoosh(1.15, 130, 4200, .62, 'toEarth'), 'te'), 'space', .35), -8); P(5.6, R(wide(whoosh(1.5, 220, 2400, .35, 'fpv'), 'fp'), 'city', .3), -13); P(5.55, boom(1.3, 80, 34, 'arr'), -14)
    d = 4.5; city = filt(noise(d, 'city', -4), 60, 900) * .8 + filt(noise(d, 'city2', -2), 900, 5000) * .06; P(5.6, wide(city * curve(d, [(0, 0), (.3, 1), (3.0, 1), (3.3, .55), (4.4, .5), (d, .3)]), 'ct', 1.), -24)
    for i, (t, s, v) in enumerate(((5.85, 1, 45), (6.35, -1, 60), (6.7, 1, 52), (7.45, -1, 24))): P(t, R(pass_by(1.1, ('car', i), 420, 5, v, s), 'city', .25), -17)
    for t, f, p in ((6.2, 392, -.7), (6.36, 392, -.7), (7.75, 330, .8)): h = (osc(f, .11, 'saw') + osc(f * 1.26, .11, 'saw')) * adsr(.11, .01, .03); P(t, R(stereo(filt(h, 300, 2500), p), 'city', .9, .35), -33)
    d = 3.15; P(6.95, R(engine_bike(d, [(0, 2600), (.25, 1500), (.8, 1150), (2.9, 1120), (d, 1500)], 'idle') * curve(d, [(0, 0), (.08, 1), (1.7, .85), (1.78, .45), (2.8, .45), (d, .8)]), 'city', .1), -17)
    P(E['notify'], R(chime([1174.7, 1568., 2093.], .075), 'room', .3), -11); P(E['notify'] - .01, sat(osc(155, .22) * adsr(.22, .01, .03), 2), -22); P(E['notify'] + .30, sat(osc(155, .16) * adsr(.16, .01, .03), 2), -22)
    P(7.92, R(whoosh(.55, 500, 5200, .6, 'map'), 'room', .2), -19); [P(8.0 + .09 * i, beep(900 * 1.122 ** i, .05), -27, -.4 + .12 * i) for i in range(5)]; P(E['destination'], R(boom(1.4, 130, 41, 'dest'), 'hall', .25), -9); P(E['destination'], R(chime([587.3, 784.], .1, 1.2), 'hall', .5), -17)
    P(8.95, R(cloth(.35, 2), 'city', .1), -24); P(9.1, wide(wind(.9, 'pause') * adsr(.9, .3, .3), 'pw'), -27)                                                     # the comic silence: wind, leather, idle
    P(E['visor'] - .10, servo(.10, 700, 1500, 'vis'), -28); P(E['visor'], R(add(metal(.25, 760, 'visor', 9, ring=.03) * .6, thud(.2, 260, 110, .03, .4, 'v') * .8), 'metal', .25), -11)
    P(E['button'], R(add(thud(.3, 240, 80, .05, .6, 'btn'), metal(.3, 1500, 'btn', 6, ring=.03) * .3), 'metal', .3), -8); P(E['button'] + .02, R(osc(curve(.75, [(0, 190), (.75, 1500)], 'exp'), shape='saw') * adsr(.75, .08, .12) * .22, 'hall', .4), -20)
    # 3 Transformation
    P(9.95, R(wide(rumble(6., 24, 130, 'tr') * curve(6., [(0, .1), (.9, .5), (4.9, .7), (6, 1.4)]), 'tr'), 'hall', .1), -21)
    P(10.05, R(hydraulic(.75, True, 'legs'), 'city', .2), -13, -.1); P(10.25, R(servo(.5, 380, 900, 'cov'), 'city', .2), -22, .5); P(E['LAND'], R(lock(88, 'land', 1.35), 'city', .35), -3.5); P(E['LAND'] + .01, spark(.6, 'land'), -21); P(E['LAND'] + .02, R(filt(noise(.9, 'dustl', -2), 150, 2500) * decay(.9, .2, .02), 'city', .2), -20)
    P(11.1, R(servo(.95, 260, 640, 'wh1'), 'city', .2), -19, -.4); P(11.2, R(hydraulic(.9, False, 'wh2'), 'city', .2), -16, .3); P(E['WHEEL'], R(lock(128, 'wheel', 1.), 'city', .3), -6)
    P(12.25, R(hydraulic(.5, True, 'sp1'), 'city', .2), -14, .6); P(E['SPAN1'], R(stereo(lock(150, 'span1', 1.), .5), 'city', .3), -6); P(12.86, R(hydraulic(.28, True, 'sp2'), 'city', .2), -15, -.6); P(E['SPAN2'], R(stereo(lock(142, 'span2', 1.05), -.5), 'city', .3), -5.5); P(E['SPAN2'], spark(.5, 'sp'), -23)
    P(13.25, R(servo(.40, 420, 1250, 'tip'), 'city', .2), -21, .3); P(E['TIP'], R(lock(240, 'tip', .75), 'city', .3), -9); P(13.75, R(hydraulic(.5, True, 'nose'), 'city', .2), -16); P(E['NOSE'], R(lock(118, 'nose', 1.1), 'city', .3), -5.5)
    P(14.05, R(whoosh(.5, 700, 4200, .85, 'can'), 'metal', .3), -19); P(E['CANOPY'], R(lock(300, 'can', .8) * .8, 'metal', .35), -8); P(E['CANOPY'] + .03, R(hiss(.8, 6500, 'seal', .16), 'metal', .2), -17); P(E['HULL'], R(lock(74, 'hull', 1.5), 'hall', .35), -3)
    for i in range(16): r = rng(('tick', i)); P(10.2 + i * .30 + r.uniform(-.05, .05), R(metal(.2, r.uniform(500, 1900), ('t', i), 7, ring=.03), 'city', .2), -26 - r.uniform(0, 4), r.uniform(-.8, .8))
    d = 1.0; P(E['power'] - .05, R(osc(curve(d, [(0, 110), (.6, 440), (d, 660)], 'exp'), shape='saw') * .3 * adsr(d, .1, .2) + osc(curve(d, [(0, 440), (d, 1760)], 'exp')) * .2 * adsr(d, .2, .2), 'hall', .4), -17)
    d = 1.05; P(14.95, wide(jet(d, [(0, .02), (.35, .18), (d, .55)], 'ign'), 'ig'), -13); P(E['power'], R(whoosh(.7, 120, 1800, .9, 'ign'), 'hall', .2), -13)
    # 4 Escape
    d = 4.2; P(E['launch'] - .02, R(boom(3., 90, 24, 'launch'), 'canyon', .3), -1.5); P(E['launch'] - .02, wide(jet(d, [(0, 1), (.8, .9), (2.0, .85), (3.0, .5), (3.7, .12), (d, 0)], 'launch', 1.3), 'la', .8), -6.5); P(E['launch'], R(wide(whoosh(1.3, 140, 3600, .25, 'la2'), 'l2'), 'city', .3), -12)
    P(E['cloud_in'] - .25, R(wide(whoosh(.9, 260, 5200, .4, 'c1'), 'c1'), 'canyon', .3), -9); P(18.0, wide(wind(1.3, 'cl') * adsr(1.3, .08, .5), 'cw'), -14); P(E['cloud_out'] - .15, R(wide(whoosh(.8, 300, 3800, .3, 'c2'), 'c2'), 'space', .5), -12)
    # 5 Race: heard from inside the cockpit, so the vacuum stays believable and still has weight
    d = 8.3; P(19.6, wide(filt(jet(d, [(0, .0), (.5, .28), (3.4, .34), (3.6, .95), (4.6, .9), (4.7, .45), (5.75, .45), (5.85, 1.), (7.4, .7), (d, .35)], 'race', 1.1), None, 2600), 'ra', .8), -11); P(19.7, wide(filt(noise(d, 'cab', -4), 60, 600), 'cab') * .5, -30)
    for i, (t, s, v, f) in enumerate(((20.1, 1, 60, 160), (E['rock1'] - .5, -1, 90, 120), (E['rock2'] - .5, 1, 110, 140), (22.0, -1, 80, 130), (23.4, 1, 130, 170), (25.35, -1, 120, 150), (26.3, 1, 90, 120))): P(t, R(pass_by(1.05, ('rock', i), f, 4, v, s), 'space', .25), -8)
    P(20.7, R(pass_by(1.6, 'rival', 900, 5, 55, -1), 'space', .3), -10)
    for i in range(3): P(22.0 + i * .22, R(beep(1568, .08), 'metal', .2), -23, .3)
    P(E['boost_press'], R(thud(.3, 260, 80, .05, .5, 'bp') + metal(.3, 1700, 'bp', 6, ring=.03) * .3, 'metal', .3), -9); P(E['boost_press'] + .02, R(osc(curve(.3, [(0, 220), (.3, 1900)], 'exp'), shape='saw') * adsr(.3, .03, .03) * .3, 'metal', .3), -18); P(E['boost'], R(boom(2.2, 120, 30, 'boost'), 'space', .3), -2.5); P(E['boost'], R(wide(whoosh(1.1, 200, 6000, .12, 'bo'), 'bo'), 'space', .35), -8); P(E['boost'], R(spark(.9, 'el') * .8, 'space', .3), -20)
    P(E['slow_in'] - .12, R(wide(whoosh(.55, 3800, 180, .35, 'slow'), 'sl'), 'space', .5), -11); P(E['slow_in'], R(boom(1.6, 60, 22, 'sl'), 'space', .5), -8); P(E['slow_out'] - .55, R(wide(whoosh(.75, 160, 5200, .78, 'unslow'), 'us'), 'space', .3), -10); P(E['slow_out'], R(boom(1.8, 110, 30, 'us'), 'space', .3), -5); P(E['overtake'] - .4, R(pass_by(1.1, 'rival2', 1100, 3, 75, 1), 'space', .3), -8)
    # 6 Entry and landing
    d = 1.75; P(27.75, wide(sweep(noise(d, 'entry', -2.5), lambda q, t: lowpass(L((0, 200), (.5, 2400), (1.2, 1500), (d, 300)))(q, t)) * curve(d, [(0, 0), (.3, 1), (1.1, .9), (d, 0)]) * (1 + .4 * filt(noise(d, 'flut'), None, 22) * 9), 'en', .9), -9); P(E['entry'], R(boom(2.6, 85, 25, 'en'), 'canyon', .4), -3)
    P(E['gear'] - .35, R(hydraulic(.45, True, 'gear'), 'metal', .25), -15); P(E['gear'] + .12, R(lock(170, 'gear', .9), 'metal', .3), -9)
    d = 2.45; P(28.95, wide(jet(d, [(0, .0), (.35, .75), (1.4, .85), (1.95, .8), (2.15, .3), (d, 0)], 'retro', 1.2), 're', .8), -6.5); P(29.5, wide(filt(noise(2.2, 'dust', -2), 300, 5000) * curve(2.2, [(0, 0), (.6, 1), (1.6, .9), (2.2, 0)]), 'du', 1.), -21)
    P(E['touchdown'], R(lock(66, 'td', 1.5), 'canyon', .3), -3); P(E['touchdown'] + .06, R(hydraulic(.35, False, 'td'), 'canyon', .2), -16); P(E['touchdown'] + .1, R(metal(1.2, 210, 'settle', 12, ring=.25) * .3, 'canyon', .3), -19)
    P(E['cutoff'], osc(curve(1.4, [(0, 1700), (1.4, 180)], 'exp')) * adsr(1.4, .02, 1.) * .3, -25); [P(31.5 + .17 * i, R(metal(.15, 1800 + 300 * i, ('cool', i), 5, ring=.02), 'canyon', .2), -31, .3) for i in range(6)]
    P(E['canopy_open'], R(hiss(1.0, 5200, 'co', .28), 'canyon', .25), -13); P(E['canopy_open'] + .05, R(servo(.65, 260, 560, 'co'), 'canyon', .2), -22); P(31.0, wide(wind(2.1, 'm2') * adsr(2.1, .5, .3), 'm2'), -22)
    for i in (1, 2, 3): P(E[f'step{i}'], R(step(i), 'canyon', .12), -11, -.15 + .1 * i); P(E[f'step{i}'] - .16, cloth(.3, i + 5), -27)
    # 7 Delivery
    P(E['airlock'], R(lock(96, 'air', .8), 'metal', .4), -11); P(E['airlock'] + .08, R(hiss(.8, 4300, 'air', .22), 'metal', .4), -13); P(E['airlock'] + .1, R(hydraulic(.5, False, 'door'), 'metal', .3), -20); d = 4.0; P(33.05, wide(((osc(60, d) + .5 * osc(120, d)) * .4 + filt(noise(d, 'hab', -2), 150, 2500) * .12) * adsr(d, .2, .3), 'hb'), -31)
    P(33.72, R(step('a', .1), 'metal', .25), -17); P(E['handover'], R(cloth(.45, 'bag'), 'room', .25), -13); P(E['handover'] + .05, R(thud(.2, 150, 80, .04, .2, 'bag'), 'room', .25), -18); P(E['reveal'], R(cloth(.25, 'paper') + filt(noise(.25, 'pap'), 2500, 9000) * decay(.25, .05) * .3, 'room', .25), -17); P(E['reveal'] + .1, wide(filt(noise(.6, 'steam', 0), 4000, 12000) * adsr(.6, .2, .3), 'st'), -36)
    P(E['text'], R(beep(1046, .09), 'room', .3), -17); P(E['text'] + .09, R(beep(784, .13), 'room', .3), -17); P(E['thumb'], R(cloth(.25, 'th'), 'room', .2), -21); P(E['thumb'] + .02, R(chime([1318.5, 1975.5], .06, .7), 'room', .4), -18)
    d = 1.5; P(36.35, R(filt(jet(d, [(0, .1), (.7, .28), (d, .4)], 'late'), 60, 900), 'metal', .4), -27, -.6)                                          # the rival, still on its way outside the window
    # 8 Brand
    P(E['wipe'] - .25, R(wide(whoosh(1.0, 150, 7000, .42, 'wipe'), 'wi'), 'hall', .35), -5); P(E['wipe'] - .1, wide(jet(.95, [(0, .2), (.3, 1), (.95, 0)], 'wipe', 1.2), 'wj'), -10); P(E['logo'], R(boom(2.2, 105, 32, 'logo'), 'hall', .3), -5); P(E['tagline'], R(whoosh(.4, 1200, 6500, .5, 'tg'), 'hall', .3), -24); P(E['tagline'] + .02, R(thud(.35, 200, 90, .06, .3, 'tg'), 'hall', .3), -15)
    return S.x
