"""ToonBench v1 core: original 2D characters, scripted actions, rendering.

Design in one paragraph
-----------------------
Every sequence is defined by (character, action, intent). The *intent* (effort,
direction, start position) is shared by all characters for a given intent_id. Each
*morphology* has its own dynamics (how far a given effort carries it, how high it
jumps, how fast it turns), and its own way of executing the action (legs, squash,
slither, floating parts). Appearance (colour, spots) never changes dynamics or
silhouette. Therefore the ground truth for transferring an action from character A
to character B is simply the sequence (B, same action, same intent_id).
"""
import math

import numpy as np
from PIL import Image, ImageDraw

W = 128           # output size (px)
SS = 4            # supersampling factor for anti-aliasing
GROUND = 110      # ground line, px from top
CHAR_SCALE = 1.3  # character size multiplier
T = 12            # frames per sequence
BG = (244, 241, 234)
GROUND_COL = (200, 192, 180)
ACTIONS = ["run", "jump", "fall", "turn", "crouch"]

# Character-specific dynamics: the response to the same intent differs by morphology.
MORPH = {
    "quadruped":  dict(run_speed=4.2, gait=0.95, jump_gain=34, fall_g=1.6, bounce=0.10, turn_rate=1.0, crouch=0.55, bob=1.2, squash=0.6),
    "biped":      dict(run_speed=3.0, gait=0.80, jump_gain=28, fall_g=1.4, bounce=0.05, turn_rate=1.4, crouch=0.45, bob=1.5, squash=0.5),
    "blob":       dict(run_speed=2.2, gait=0.60, jump_gain=40, fall_g=1.3, bounce=0.35, turn_rate=0.8, crouch=0.70, bob=6.0, squash=1.6),
    "limbless":   dict(run_speed=2.6, gait=1.10, jump_gain=18, fall_g=1.5, bounce=0.02, turn_rate=0.7, crouch=0.60, bob=0.0, squash=0.8),
    "multilimb":  dict(run_speed=3.6, gait=1.50, jump_gain=22, fall_g=1.1, bounce=0.15, turn_rate=1.6, crouch=0.35, bob=0.6, squash=0.4),
    "disjointed": dict(run_speed=3.3, gait=0.85, jump_gain=30, fall_g=1.0, bounce=0.20, turn_rate=1.2, crouch=0.50, bob=2.0, squash=0.5),
}
MORPHS = list(MORPH)

# Six palettes; each palette is used by two different morphologies, so colour never identifies body plan.
PALETTES = [(240, 140, 60), (60, 170, 165), (150, 110, 200), (110, 180, 80), (235, 110, 150), (80, 130, 220)]


def characters():
    """12 characters: 6 morphologies x 2 appearances. Appearance = palette + pattern + eye colour."""
    out = []
    for i, m in enumerate(MORPHS):
        for a in (0, 1):
            pal = PALETTES[i] if a == 0 else PALETTES[(i + 3) % 6]
            out.append(dict(
                character_id=f"{m}_a{a + 1}", morphology=m, appearance=f"a{a + 1}",
                fill=pal, pattern="plain" if a == 0 else "spots",
                eye=(30, 30, 40) if a == 0 else (40, 60, 140),
            ))
    return out


# ---------------------------------------------------------------- intents and actions

def sample_intents(action, n, seed=0):
    """Intent = what the action is asked to do. Shared across all characters for a given intent_id."""
    rng = np.random.default_rng(1000 * ACTIONS.index(action) + seed)
    max_run = max(d["run_speed"] for d in MORPH.values()) * (T - 1)
    out = []
    for k in range(n):
        e = float(rng.uniform(0.6, 1.0))
        d = int(rng.choice([-1, 1]))
        if action == "run":
            lo, hi = 36, W - 36 - max_run
            x0 = float(rng.uniform(lo, max(lo, hi)))
            x0 = x0 if d > 0 else W - x0
        else:
            x0 = float(rng.uniform(46, W - 46))
        out.append(dict(intent_id=k, effort=round(e, 4), direction=d, x0=round(x0, 2)))
    return out


def states(action, intent, morph):
    """Per-frame state for one character. The fields are interpreted by each morphology's drawer."""
    D = MORPH[morph]
    e, d, x0 = intent["effort"], intent["direction"], intent["x0"]
    S = []
    for t in range(T):
        s = dict(x=x0, y=0.0, fs=float(d), phase=0.0, v=0.0, c=0.0, sq=0.0, f=0.0)
        if action == "run":
            s["x"] = x0 + d * e * D["run_speed"] * t
            s["phase"] = D["gait"] * t * (0.7 + 0.6 * e) * 2
            s["v"] = 1.0
            s["y"] = D["bob"] * abs(math.sin(s["phase"]))
            s["sq"] = 0.25 * D["squash"] * math.cos(2 * s["phase"])
        elif action == "jump":
            H = e * D["jump_gain"]
            s["x"] = x0 + d * min(max(t - 3, 0), 6) * 1.3 * e
            if t < 3:
                s["c"] = 0.6 * e * t / 2
                s["sq"] = 0.4 * e * D["squash"] * t / 2
            elif t <= 9:
                tau = (t - 3) / 6
                s["y"] = H * 4 * tau * (1 - tau)
                s["sq"] = -0.35 * D["squash"] if t == 3 else (-0.15 * D["squash"] if t == 4 else 0.0)
                s["f"] = 0.5
            else:
                s["c"] = 0.4 * e * (12 - t) / 2
                s["sq"] = 0.35 * e * D["squash"] * (12 - t) / 2
        elif action == "fall":
            h0 = 30 + 18 * e
            tt = max(t - 1, 0)
            y = h0 - 0.5 * D["fall_g"] * tt * tt
            if y > 0:
                s["y"], s["f"] = y, 1.0
            else:
                t_hit = math.sqrt(2 * h0 / D["fall_g"]) + 1
                k = t - t_hit
                s["y"] = D["bounce"] * h0 * 0.35 * max(0.0, math.sin(math.pi * k / 3)) if k < 3 else 0.0
                s["sq"] = D["squash"] * 0.6 * math.exp(-0.8 * k)
                s["c"] = 0.5 * math.exp(-0.8 * k)
        elif action == "turn":
            r = D["turn_rate"] * (0.6 + 0.4 * e) * 0.17
            p = min(max((t - 1) * r, 0.0), 1.0)
            fs = d * math.cos(math.pi * p)
            s["fs"] = math.copysign(max(abs(fs), 0.12), fs if fs != 0 else -d)
            s["c"] = 0.15 * math.sin(math.pi * p)
        elif action == "crouch":
            depth = min(0.9, 1.4 * e * D["crouch"])
            s["c"] = depth * float(np.clip(1.6 * math.sin(math.pi * t / (T - 1)), 0, 1))
            s["sq"] = 0.5 * s["c"] * D["squash"]
        S.append(s)
    return S


# ---------------------------------------------------------------- drawing

def shade(col, k):
    return tuple(int(max(0, min(255, c * k))) for c in col)


def lighten(col, k=0.45):
    return tuple(int(c + (255 - c) * k) for c in col)


class Pen:
    """Maps local character coordinates (x forward, y up, origin at root) to the canvas."""

    def __init__(self, draw, s):
        self.d, self.s = draw, s
        self.sx = 1 + 0.35 * s["sq"]
        self.sy = 1 - 0.35 * s["sq"]

    def P(self, lx, ly):
        s = self.s
        k = CHAR_SCALE
        return ((s["x"] + s["fs"] * lx * k * self.sx) * SS, (GROUND - s["y"] - ly * k * self.sy) * SS)

    def ellipse(self, cx, cy, rx, ry, fill, rot=0.0, outline=True, n=28):
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n
            ex, ey = rx * math.cos(a), ry * math.sin(a)
            pts.append(self.P(cx + ex * math.cos(rot) - ey * math.sin(rot), cy + ex * math.sin(rot) + ey * math.cos(rot)))
        self.d.polygon(pts, fill=fill, outline=shade(fill, 0.55) if outline else None, width=SS)

    def limb(self, p0, p1, w, col):
        a, b = self.P(*p0), self.P(*p1)
        ww = w * SS * CHAR_SCALE
        self.d.line([a, b], fill=col, width=int(ww))
        for (X, Y) in (a, b):
            r = ww / 2
            self.d.ellipse([X - r, Y - r, X + r, Y + r], fill=col)

    def eye(self, cx, cy, r, col):
        self.ellipse(cx, cy, r, r, (255, 255, 255), outline=False)
        self.ellipse(cx + 0.35 * r, cy, 0.55 * r, 0.6 * r, col, outline=False)


def leg_end(hx, hy, L, ang):
    return hx + L * math.sin(ang), hy - L * math.cos(ang)


def draw_quadruped(p, s, ch):
    fill, far = ch["fill"], shade(ch["fill"], 0.75)
    L = 10 * (1 - 0.6 * s["c"])
    hy = L + 1
    legs = [(9, 0.0), (-9, math.pi)]
    for near in (False, True):
        for hx, off in legs:
            ang = 0.55 * s["v"] * math.sin(s["phase"] + off + (math.pi if near else 0)) + 0.6 * s["f"] * (1 if hx > 0 else -1)
            p.limb((hx, hy), leg_end(hx, hy, L, ang), 3.2, fill if near else far)
        if not near:
            p.limb((-14, hy + 5), (-21, hy + 10 + 2 * math.sin(s["phase"])), 2.2, far)  # tail
            p.ellipse(0, hy + 4, 15, 7, fill)
            if ch["pattern"] == "spots":
                for sx_, sy_ in ((-6, 5), (1, 6), (6, 3)):
                    p.ellipse(sx_, hy + sy_, 2.0, 1.6, lighten(fill), outline=False)
    p.ellipse(16, hy + 11, 6.5, 6.0, fill)
    p.limb((13, hy + 16), (12, hy + 21), 2.4, fill)  # ear
    p.eye(18.5, hy + 12, 1.8, ch["eye"])


def draw_biped(p, s, ch):
    fill, far = ch["fill"], shade(ch["fill"], 0.75)
    L = 11 * (1 - 0.6 * s["c"])
    hy = L
    sh = hy + 15
    for near in (False, True):
        o = 0 if near else math.pi
        a_leg = 0.6 * s["v"] * math.sin(s["phase"] + o) + 0.45 * s["f"] * (1 if near else -1)
        p.limb((0, hy), leg_end(0, hy, L, a_leg), 3.4, fill if near else far)
        if not near:
            a_arm = -0.7 * s["v"] * math.sin(s["phase"] + o) + 2.4 * s["f"]
            p.limb((0, sh), leg_end(0, sh, 9, math.pi - a_arm), 2.6, far)
            p.ellipse(0, hy + 9, 7, 10, fill)
            if ch["pattern"] == "spots":
                for sy_ in (5, 10, 14):
                    p.ellipse(1, hy + sy_, 1.8, 1.6, lighten(fill), outline=False)
    a_arm = -0.7 * s["v"] * math.sin(s["phase"]) - 2.4 * s["f"]
    p.limb((0, sh), leg_end(0, sh, 9, math.pi - a_arm), 2.6, fill)
    p.ellipse(1, hy + 24, 6.5, 6.5, fill)
    p.eye(3.5, hy + 25, 1.8, ch["eye"])


def draw_blob(p, s, ch):
    fill = ch["fill"]
    p.ellipse(0, 12, 14, 12, fill)
    if ch["pattern"] == "spots":
        for sx_, sy_ in ((-6, 8), (-1, 16), (4, 6)):
            p.ellipse(sx_, sy_, 2.2, 1.8, lighten(fill), outline=False)
    p.eye(6, 15, 2.6, ch["eye"])
    p.eye(10.5, 15, 1.8, ch["eye"])


def draw_limbless(p, s, ch):
    fill = ch["fill"]
    N = 12
    sp = 2.8 * (1 - 0.4 * s["c"])
    amp = 1.6 * s["v"] + 0.6 + 3.5 * s["c"]
    pts = []
    air = min(s["y"] / 10.0, 1.0)
    for i in range(N):
        lx = 12 - i * sp
        ly = 3.5 + amp * math.sin(0.9 * i - 2.2 * s["phase"]) + 5 * air * math.sin(math.pi * i / (N - 1)) + 2.5 * s["f"] * math.sin(1.7 * i)
        pts.append((lx, ly))
    for i in range(N - 1, -1, -1):
        r = 4.0 - 2.3 * i / (N - 1)
        p.ellipse(pts[i][0], pts[i][1], r, r, fill, outline=(i == N - 1 or i % 3 == 0))
        if ch["pattern"] == "spots" and i % 3 == 1:
            p.ellipse(pts[i][0], pts[i][1] + 0.5, 1.3, 1.1, lighten(fill), outline=False)
    hx, hy = pts[0]
    p.ellipse(hx + 3, hy + 1, 5, 3.8, fill)
    p.eye(hx + 5, hy + 2, 1.6, ch["eye"])


def draw_multilimb(p, s, ch):
    fill, far = ch["fill"], shade(ch["fill"], 0.7)
    L = 7 * (1 - 0.6 * s["c"])
    hy = L
    hips = [(-6, 0.0, -0.45), (0, math.pi, 0.0), (6, 0.0, 0.45)]
    for near in (False, True):
        for hx, off, base in hips:
            o = off + (0 if near else math.pi)
            ang = base + 0.5 * s["v"] * math.sin(s["phase"] + o) + 0.8 * s["f"] * (1 if hx >= 0 else -1)
            kx, ky = hx + 3 * math.sin(base), hy + 3.5
            p.limb((hx, hy + 2), (kx, ky), 1.8, fill if near else far)
            p.limb((kx, ky), leg_end(kx, ky, L + 3.5, ang), 1.6, fill if near else far)
        if not near:
            p.ellipse(0, hy + 4, 10, 6, fill)
            if ch["pattern"] == "spots":
                for sx_ in (-5, 0, 5):
                    p.ellipse(sx_, hy + 6, 1.7, 1.5, lighten(fill), outline=False)
    p.ellipse(11, hy + 5, 4.5, 4.2, fill)
    p.limb((12, hy + 8.5), (15 + s["f"] * 2, hy + 13), 1.0, shade(fill, 0.55))
    p.eye(12.5, hy + 5.6, 1.4, ch["eye"])


def draw_disjointed(p, s, ch):
    fill, far = ch["fill"], shade(ch["fill"], 0.75)
    gap = 1 - 0.6 * s["c"]
    by = 13 * gap + 3
    for near in (False, True):
        o = 0 if near else math.pi
        ph = s["phase"] + o
        fx = (1.5 if near else -1.5) + 4.5 * s["v"] * math.sin(ph) + 5 * s["f"] * (1 if near else -1)
        fy = 2 + 2.5 * s["v"] * max(0.0, math.cos(ph)) - 1.5 * s["f"]
        p.ellipse(fx + 1.5, fy, 3.6, 2.2, fill if near else far)
        if not near:
            hx_ = -10 - 3 * s["f"] + 2.5 * s["v"] * math.sin(ph + math.pi)
            p.ellipse(hx_, by + 2 + 6 * s["f"], 2.5, 2.5, far)
            p.ellipse(0, by, 8, 8, fill)
            if ch["pattern"] == "spots":
                for sx_, sy_ in ((-3, -2), (2, 2), (3, -3)):
                    p.ellipse(sx_, by + sy_, 1.7, 1.5, lighten(fill), outline=False)
    hx_ = 10 + 3 * s["f"] + 2.5 * s["v"] * math.sin(s["phase"])
    p.ellipse(hx_, by + 2 + 6 * s["f"], 2.5, 2.5, fill)
    p.ellipse(1, by + 14 * gap + 2, 6.5, 6, fill)
    p.eye(3.5, by + 14 * gap + 3, 1.8, ch["eye"])


DRAW = {"quadruped": draw_quadruped, "biped": draw_biped, "blob": draw_blob,
        "limbless": draw_limbless, "multilimb": draw_multilimb, "disjointed": draw_disjointed}


def _canvas():
    img = Image.new("RGB", (W * SS, W * SS), BG)
    ImageDraw.Draw(img).line([(0, GROUND * SS + SS), (W * SS, GROUND * SS + SS)], fill=GROUND_COL, width=SS)
    return img


def _draw_char(img, s, ch):
    DRAW[ch["morphology"]](Pen(ImageDraw.Draw(img), s), s, ch)


def _lerp(a, b, k):
    return {key: a[key] + (b[key] - a[key]) * k for key in a}


def render_frame(S, t, ch, smear=False):
    """Render frame t. With smear=True, fast motion leaves ghost copies (multiple-image smear)."""
    img = _canvas()
    if smear and t > 0:
        a, b = S[t - 1], S[t]
        dist = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        if dist > 3.0:
            for k, alpha in ((0.33, 70), (0.66, 120)):
                ghost = _canvas()
                _draw_char(ghost, _lerp(a, b, k), ch)
                mask = Image.eval(_diff_mask(ghost), lambda v: alpha if v else 0)
                img.paste(ghost, (0, 0), mask)
    _draw_char(img, S[t], ch)
    return img.resize((W, W), Image.LANCZOS)


_BG_CACHE = {}


def _diff_mask(img):
    key = img.size
    if key not in _BG_CACHE:
        _BG_CACHE[key] = np.asarray(_canvas(), np.int16)
    d = np.abs(np.asarray(img, np.int16) - _BG_CACHE[key]).sum(-1) > 12
    return Image.fromarray((d * 255).astype(np.uint8))


def character_mask(frame_rgb):
    """Pixels that belong to the character in a 128x128 frame (background and ground removed)."""
    bg = np.asarray(_canvas().resize((W, W), Image.LANCZOS), np.int16)
    return np.abs(np.asarray(frame_rgb, np.int16) - bg).sum(-1) > 30


def transfer_target(seq, target_character_id):
    """Ground truth for transferring seq's action to another character: same action and intent."""
    return dict(character_id=target_character_id, action=seq["action"], intent_id=seq["intent_id"],
                variant=seq["variant"])
