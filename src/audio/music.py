"""Original score, 120 BPM, D minor with Hijaz colour (D Eb F# G A Bb C): a hybrid of trailer percussion, brass, strings and an oud/qanun-like plucked voice. All synthesised, no samples, no quotation of an existing tune."""
from .synth import *
from ..animation.edit import EVENTS as E
B = .5                                                                          # one beat
N = {n: i for i, n in enumerate(('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B'))}
def hz(n): return 440. * 2 ** ((N[n[:-1]] + 12 * (int(n[-1]) + 1) - 69) / 12)
# ------------------------------------------------------------------ instruments
def pad(notes, d, a=.6, r=.8, cut=1400, tag='pad'): x = sum(saws(hz(n), d, 5, .16, (tag, n)) for n in notes) / len(notes); return filt(x, 60, cut) * adsr(d, a, r)[:, None]
def spic(n, d=.13, bright=3800, acc=1.): x = saws(hz(n), d + .10, 5, .10, ('sp', n)); e = decay(d + .10, d * .55, .006)[:, None]; return (filt(x, 140, bright) + .06 * filt(noise(d + .10, ('bow', n)), 1500, 7000)[:, None]) * e * acc
def brass(n, d, cut=2300, a=.045, tag='br'):
    x = saws(hz(n), d, 6, .09, (tag, n)); lo, hi = filt(x, 70, cut * .35), filt(x, 70, cut); k = (np.clip(T(d) / (a * 3), 0, 1) * np.clip((d - T(d)) / .25, 0, 1))[:, None]; return sat((lo * (1 - k) + hi * k) * adsr(d, a, min(.22, d * .4))[:, None] * 1.3, 1.3)
def braam(d=1.7, notes=('D1', 'D2', 'A2'), cut=1300):
    x = sum(saws(hz(n), d, 7, .20, ('bm', n)) for n in notes); m = curve(d, [(0, .25), (.09, 1), (d * .4, .55), (d, .12)])[:, None]; y = filt(x, 30, 260) * 1.1 + filt(x, 200, cut) * m; return sat(y * adsr(d, .012, d * .6)[:, None], 2.1)
def bass(n, d=.22, cut=700): f = hz(n); x = osc(f, d, 'saw') * .7 + osc(f * .5, d) * .9; return sat(sweep(x, lowpass(L((0, cut * 2.2), (d, cut * .5)), 1.5), 512) * adsr(d, .004, .05), 1.5)
def taiko(v=1., tag=0): return sat(add(thud(1.1, 150, 52, .24, .35, ('tk', tag)), filt(noise(.25, ('tn', tag), -2), 180, 1800) * decay(.25, .035, .001) * .5) * v, 1.5)
def kick(): return sat(thud(.42, 190, 46, .11, .4, 'kk'), 1.8)
def snare(tag=0): return add(modal(.2, [186, 332], [1, .6], [.05, .03], 's') * .7, filt(noise(.28, ('sn', tag)), 1300, 9000) * decay(.28, .065, .001) * .7)
def hat(d=.05, tag=0): return filt(noise(d, ('ht', tag)), 7000, 16000) * decay(d, d * .3, .0006)
def dum(): return add(thud(.45, 165, 82, .11, .12, 'dm'), modal(.3, [168, 251], [.3, .15], [.07, .04], 'dm2'))
def tek(tag=0): return add(modal(.16, [780, 1230, 2310, 3170], [.7, 1, .5, .3], [.022, .018, .012, .009], ('tk', tag)), filt(noise(.05, ('tkn', tag)), 1800, 9000) * decay(.05, .006, .0004) * .6)
def oud(n, d=.8, v=1.):
    f = hz(n); a, b = pluck(f, d, ('o1', n), .42, .9935), pluck(f * 1.0024, d, ('o2', n), .5, .993); m = max(len(a), len(b)); x = (a + b)[:m] * .5; body = np.exp(-T(.03) / .006) * np.sin(TAU * 205 * T(.03)); return filt(x + .25 * sg.fftconvolve(x, body)[:m] / 30, 70, 6500) * v
def qanun(n, d=1.2): f = hz(n); return sum(pluck(f * q, d, (f'q{i}', n), .8, .9975) for i, q in enumerate((1., 1.0018, .9985))) / 3
def bell(n, d=2.4): f = hz(n); return modal(d, [f, 2.76 * f, 5.4 * f], [1, .28, .08], [.9, .35, .12], n) * np.clip(T(d) / .004, 0, 1)
def riser(d, tag=0, f0='D2', octs=2.): f = hz(f0) * 2 ** (octs * (T(d) / d) ** 1.6); x = osc(f, shape='saw') * .4 + osc(f * 1.007, shape='saw') * .4; e = (T(d) / d) ** 2.; n = sweep(noise(d, ('rs', tag), -1), band(L((0, 300), (d, 9000)), 1.)); return wide((filt(x, 120, 5000) * .5 + n[:len(x)] * .55) * e * np.clip((d - T(d)) / .02, 0, 1), ('rs', tag))
def track():
    """-> dict of stems (N,2)."""
    st = {k: Track() for k in ('pads', 'perc', 'low', 'lead', 'pluck')}; Pd, Pc, Lo, Le, Pl = (st[k].put for k in st); R = reverb
    # 0-5 Mars: thin air, one lonely string; the order wakes the pulse
    Pd(0., R(pad(('D2', 'A2', 'Eb3'), 3.0, .7, .9, 700, 'm1'), 'space', .7), -15); Pd(.15, R(pad(('A4', 'D5'), 2.6, 1.0, 1.0, 2600, 'm2'), 'space', .8), -24); Lo(.0, wide(osc(hz('D1'), 2.7) * adsr(2.7, .5, .7), 'dr'), -17)
    for t, n in ((1.15, 'D5'), (1.65, 'Eb5'), (1.9, 'F#5')): Pl(t, R(bell(n), 'space', .6), -21)
    Pl(3.55, R(oud('D3', .9), 'room', .35), -13); Pl(3.80, R(oud('F#3', .5), 'room', .35), -16)
    for i, n in enumerate(('D3', 'D3', 'Eb3', 'D3', 'F#3', 'D3', 'G3', 'A3')): Pl(4.0 + i * .125, R(oud(n, .5), 'room', .3), -15 + .4 * i, -.15)
    Pd(4.0, riser(1.0, 'r0', 'D3', 1.), -19)
    # 5-8.7 Riyadh groove: maqsum rhythm, oud riff, warm bass
    for b in range(2):
        t0 = 5.0 + b * 2
        for q, f in ((0, dum), (.5, tek), (1.5, tek), (2, dum), (3, tek)): t0 + q * B < E['silence'] - .05 and Pc(t0 + q * B, R(f(), 'room', .25), -8 if f is dum else -13, 0 if f is dum else .25)
        for i in range(16): t0 + i * .125 < E['silence'] - .05 and Pc(t0 + i * .125, hat(.04 if i % 4 != 2 else .09, i), -27 + 4 * (i % 4 == 2), -.3)
        for q, n in ((0, 'D2'), (1.5, 'D2'), (2, 'C2' if b else 'D2'), (3, 'Eb2'), (3.5, 'D2')): t0 + q * B < E['silence'] - .1 and Lo(t0 + q * B, bass(n, .24, 520), -11)
    for t, n, d in ((5.0, 'D4', .4), (5.25, 'Eb4', .3), (5.375, 'D4', .3), (5.5, 'F#4', .5), (5.75, 'G4', .4), (6.0, 'A4', .8), (6.5, 'Bb4', .3), (6.625, 'A4', .3), (6.75, 'G4', .3), (6.875, 'F#4', .3), (7.0, 'G4', .5), (7.25, 'F#4', .4), (7.5, 'Eb4', .4), (7.75, 'D4', .7), (8.0, 'D3', .3), (8.125, 'D3', .3), (8.25, 'Eb3', .3)): Pl(t, R(oud(n, d + .25), 'room', .3), -10 if d > .35 else -13, .12)
    Pd(5.0, pad(('D3', 'A3', 'F#4'), 3.4, .15, .3, 1500, 'riy'), -20); Pd(5.6, R(pad(('D5', 'A5'), 2.6, .5, .5, 4200, 'riyh'), 'hall', .5), -27)
    # 8.7 the band stops dead: the rider looks at the sky.  9.82 button: the machine wakes up
    Pd(9.0, riser(1.0, 'r1', 'D2', 1.), -17)
    # 10-16 transformation: ostinato that gains a layer with every lock, braam on the big ones
    ost = ('D3', 'D3', 'Eb3', 'D3', 'F3', 'D3', 'Eb3', 'C3')
    for i in range(48):
        t = 10. + i * .125; k = (t - 10) / 6; Le(t, spic(ost[i % 8], .11, 1500 + 2600 * k, 1. if i % 4 == 0 else .7), -21 + 7 * k, -.35)
        if t >= 12.19: Le(t, spic(ost[(i * 3) % 8].replace('3', '4'), .09, 2600 + 2400 * k, 1. if i % 3 == 0 else .55), -25 + 7 * k, .4)
        if t >= 13.18 and i % 2 == 0: Lo(t, bass('D2' if (i // 8) % 2 == 0 else 'Bb1', .2, 420 + 500 * k), -14 + 2 * k)
        if t >= 12.8: Pc(t, hat(.045, i), -30 + 5 * k, .3 * (-1) ** i)
    for t, g_ in ((E['LAND'], 0), (E['WHEEL'], -3), (E['SPAN2'], -1), (E['NOSE'], -2), (E['HULL'], 1)): Lo(t, R(braam(1.6 if g_ < 1 else 1.3), 'hall', .25), -7 + g_)
    for t in np.r_[np.arange(10.92, 12.9, .5), np.arange(13.0, 15.0, .25), np.arange(15.0, 15.9, .125)]: Pc(t, R(taiko(1., round(t * 8) % 5), 'hall', .25), -14 + 1.3 * (t - 11), .2 * np.sin(t * 9))
    Pd(13.0, riser(3.0, 'r2', 'D2', 2.), -10); Pd(12.0, pad(('D3', 'F3', 'A3'), 4.0, 2.5, .15, 2200, 'tr'), -18)
    # 16-20 escape: the theme
    def section(t0, chord, low, mel, g_=0., drums=True):
        d = 2.0; Pd(t0, R(pad(chord, d + .15, .03, .25, 3200, ('th', t0)), 'hall', .35), -14 + g_)
        for i in range(8): Lo(t0 + i * .25, bass(low, .21, 800), -10.5 + g_)
        for i in range(16): Le(t0 + i * .125, spic(chord[(0, 1, 2, 1)[i % 4]].translate(str.maketrans('34', '45')), .09, 5200, 1. if i % 4 == 0 else .65), -20 + g_, .4 * (-1) ** (i // 2))
        for q, n, ln in mel: Le(t0 + q * B, R(np.array(brass(n, ln * B + .08)) + .55 * brass(n[:-1] + str(int(n[-1]) - 1), ln * B + .08, 1500), 'hall', .32), -8.5 + g_)
        if drums:
            for q in (0, 1, 2, 3): Pc(t0 + q * B, kick(), -8 + g_)
            for q in (1, 3): Pc(t0 + q * B, R(snare(q), 'hall', .15), -12 + g_)
            for q, v in ((0, 0), (.75, -5), (1.5, -3), (2.5, -4), (3.25, -5), (3.5, -2), (3.75, -4)): Pc(t0 + q * B, R(taiko(1., q), 'hall', .25), -11 + v + g_, .35 * np.sin(q * 5))
            for i in range(16): Pc(t0 + i * .125, hat(.04 if i % 4 != 2 else .1, i), -25 + 3 * (i % 4 == 2) + g_, .35)
    section(16., ('D3', 'F3', 'A3'), 'D2', ((0, 'D4', 1.5), (1.5, 'A3', .5), (2, 'Bb3', 1), (3, 'C4', 1)))
    section(18., ('Bb2', 'D3', 'F3'), 'Bb1', ((0, 'D4', 2), (2, 'F4', 1), (3, 'E4', 1)), -2.)
    Pd(19.1, R(pad(('D4', 'A4', 'E5'), 1.6, .3, .9, 5000, 'orb'), 'space', .8), -17)
    # 20-23.2 the belt: pedal tone, ticking strings
    for i in range(25):
        t = 20. + i * .125; Le(t, spic(('G3', 'G3', 'A3', 'G3', 'Bb3', 'G3', 'A3', 'F#3')[i % 8], .09, 2600 + 60 * i), -19 + .12 * i, .35 * (-1) ** i)
        if i % 2 == 0: Lo(t, bass('G1' if t < 22 else 'D2', .2, 480), -13)
        if i % 4 == 2: Pc(t, hat(.1, i), -24, .3)
    for t in (20., 20.75, 21.5, 22.0, 22.5, 22.75, 22.95, 23.05): Pc(t, R(taiko(1., t), 'hall', .25), -10, .3 * np.sin(t * 7))
    Lo(20., R(braam(1.6, ('G1', 'G2', 'D3'), 900), 'space', .3), -12); Pd(21.7, riser(1.5, 'r3', 'D2', 2.), -11); Le(20.7, R(brass('Bb3', .9, 1200), 'space', .5), -17); Le(21.6, R(brass('A3', 1.1, 1300), 'space', .5), -16)
    # 23.2-24.2 boost, 24.2-25.4 the world slows down, 25.4-28 the overtake
    Lo(E['boost'], R(braam(1.2, ('D1', 'D2', 'A2'), 2200), 'hall', .25), -6)
    for i in range(8): Lo(23.2 + i * .125, bass('D2', .12, 1100), -11); Le(23.2 + i * .125, spic(('D4', 'A4', 'D5', 'A4')[i % 4], .09, 6000), -15, .4 * (-1) ** i); i % 4 == 0 and Pc(23.2 + i * .125, kick(), -8); i % 4 == 2 and Pc(23.2 + i * .125, snare(i), -12)
    Pd(24.15, R(pad(('Bb2', 'F3', 'D4', 'A4'), 1.5, .12, .25, 1800, 'slo'), 'space', .8), -11); Le(24.25, R(brass('D4', 1.15, 1100, .25), 'space', .6), -13); Lo(24.2, wide(osc(curve(1.2, [(0, 58), (1.2, 29)], 'exp')) * adsr(1.2, .05, .3), 'sd'), -13); [Pc(24.4 + i * .4, R(thud(.5, 90, 45, .09, .05, 'hb'), 'space', .4), -13) for i in range(3)]; Pd(24.9, riser(.5, 'r4', 'D3', 1.), -14)
    t0 = 25.4
    for q, n, ln in ((0, 'D4', 1.), (1., 'F4', .5), (1.5, 'E4', .5), (2., 'D4', 1.2), (3.2, 'A3', .8), (4., 'Bb3', .6), (4.6, 'C#4', .6)): Le(t0 + q * B, R(np.array(brass(n, ln * B + .08)) + .55 * brass(n[:-1] + str(int(n[-1]) - 1), ln * B + .08, 1500), 'hall', .32), -7.5)
    for i in range(21): c = ('D', 'A') if i < 8 else ('Bb', 'F') if i < 14 else ('A', 'E'); Lo(t0 + i * .125, bass(c[0] + ('2' if c[0] == 'D' else '1'), .12, 1000), -11); Le(t0 + i * .125, spic(c[i % 2] + ('4' if i % 4 < 2 else '5'), .09, 5600), -17, .4 * (-1) ** i); Pc(t0 + i * .125, hat(.04, i), -25, .35); i % 4 == 0 and Pc(t0 + i * .125, kick(), -8); i % 4 == 2 and Pc(t0 + i * .125, R(snare(i), 'hall', .15), -11.5)
    for q in (0, .75, 1.5, 2.5, 3., 3.25, 3.5, 4., 4.25, 4.5, 4.75, 5.): Pc(t0 + q * B, R(taiko(1., q), 'hall', .25), -11, .35 * np.sin(q * 5))
    Pd(t0, R(pad(('D3', 'F3', 'A3'), 1.05, .02, .2, 3400, 'o1'), 'hall', .3), -14); Pd(t0 + 1., R(pad(('Bb2', 'D3', 'F3'), .8, .02, .2, 3400, 'o2'), 'hall', .3), -14); Pd(t0 + 1.75, R(pad(('A2', 'C#3', 'E3', 'G3'), .95, .02, .3, 3600, 'o3'), 'hall', .4), -13)
    # 28-33 entry, touchdown, stillness
    Lo(28., R(braam(2.4, ('D1', 'Eb2', 'A2'), 1000), 'canyon', .35), -9); Pd(28.0, pad(('D3', 'Eb3', 'A3'), 3.0, .4, .3, 1500, 'ent'), -17)
    for i in range(int(2.9 / .125)): k = i * .125 / 2.9; Pc(28.05 + i * .125, taiko(1., i % 5), -22 + 9 * k, .4 * np.sin(i * 1.7)); Le(28.05 + i * .125, spic(('D3', 'Eb3')[i // 2 % 2], .09, 1800 + 2500 * k), -22 + 7 * k, .3 * (-1) ** i)
    Pd(29.45, riser(1.5, 'r5', 'D2', 1.), -14); Lo(E['touchdown'], R(braam(1.8, ('D1', 'D2', 'A2', 'D3'), 1500), 'canyon', .4), -8); Pc(E['touchdown'], R(taiko(1.), 'canyon', .4), -8)
    Pd(31.2, R(pad(('D3', 'A3', 'E4', 'F#4'), 2.3, .7, .6, 2400, 'calm'), 'space', .7), -15)
    for t, n in ((31.75, 'A4'), (32.0, 'Bb4'), (32.125, 'A4'), (32.25, 'G4'), (32.5, 'F#4'), (32.875, 'D4')): Pl(t, R(qanun(n), 'canyon', .5), -15, .15)
    # 33-37 delivery: small and warm; holds its breath for the joke
    for t in np.arange(33., 35.35, 1.): Pc(t, R(dum(), 'room', .25), -11); Pc(t + .25, R(tek(), 'room', .25), -17, .25); Pc(t + .75, R(tek(1), 'room', .25), -15, .25); Lo(t, bass('D2', .3, 420), -13); Lo(t + .75, bass('A1', .2, 420), -14)
    for t, n in ((33., 'D4'), (33.25, 'F#4'), (33.5, 'A4'), (33.75, 'G4'), (34., 'F#4'), (34.25, 'A4'), (34.5, 'D5'), (34.85, 'C5'), (35., 'Bb4'), (35.125, 'A4'), (35.25, 'F#4')): Pl(t, R(oud(n, .6), 'room', .3), -11, .12)
    Pd(34.75, R(pad(('G3', 'Bb3', 'D4'), .75, .15, .2, 2600, 'bg'), 'hall', .4), -18)
    for t, n in ((36.55, 'D4'), (36.625, 'Eb4'), (36.6875, 'F#4'), (36.75, 'G4'), (36.8125, 'A4'), (36.875, 'Bb4'), (36.9375, 'C#5'), (37., 'D5')): Pl(t, R(qanun(n, .8), 'room', .3), -13, -.1)
    Pd(36.4, riser(.75, 'r6', 'D3', 1.), -13)
    # 37-40 brand: full chord under the logo, five-note answer, long tail
    Lo(E['logo'], R(braam(2.0, ('D1', 'D2', 'A2'), 1700), 'hall', .4), -8); Pd(E['logo'], R(pad(('D3', 'A3', 'D4', 'F#4', 'A4'), 2.1, .02, 1.6, 4200, 'fin'), 'hall', .5), -9); Le(E['logo'], R(np.array(brass('D4', 1.6, 2600)) + .7 * brass('A3', 1.6, 2200) + .7 * brass('F#4', 1.6, 2400), 'hall', .4), -9); Pc(E['logo'], R(taiko(1.), 'hall', .4), -7)
    for t, n in ((E['logo'], 'D5'), (E['tagline'] - .20, 'A4'), (E['tagline'] - .075, 'Bb4'), (E['tagline'] + .05, 'A4'), (E['tagline'] + .30, 'F#4'), (E['tagline'] + .55, 'D5')): Pl(t, R(qanun(n, 1.6), 'hall', .45), -11)
    return {k: v.x for k, v in st.items()}
