"""ToonBench-D: body-specific dynamics that appearance does not reveal.

Built on ToonBench v1 (drawing code, body plans, actions and intents unchanged) and the v2 features
(3 shapes per body plan, 16 frames, 1-4 identical standing frames before every action). New in -D:

* MATERIAL: each character has one of 4 movement styles (stiff -> bouncy). A material scales the body plan's
  dynamics constants (jump strength, bounce, squash and stretch, bob, stride, crouch depth, fall gravity).
  It changes how the character MOVES, never how it LOOKS at rest.
* TWINS: characters with the same body plan, shape and colours but different materials. Their standing
  frames are pixel-identical, so only clips of their other actions can tell them apart.

Character = (body plan, shape, material, colour scheme): 6 x 3 x 4 x 2 = 144 characters.
Ground truth stays exact: the result of an intent on a character is a deterministic function of
(body plan, shape, material, action, intent).
"""
import math
import numpy as np
from PIL import Image, ImageDraw
import toonbench_v1_reference as v1

W, SS, GROUND = v1.W, v1.SS, v1.GROUND
T = 16                 # frames per clip (as in v2)
ACT_T = 12             # frames of the action itself (as in v1)
ACTIONS = v1.ACTIONS
MORPH, MORPHS = v1.MORPH, v1.MORPHS

# shapes: local x (length) and y (height) scale of the whole body, as in v2's s1-s3
SHAPES = {"s1": (1.00, 1.00), "s2": (1.16, 0.88), "s3": (0.88, 1.12)}

# materials: multiplicative factors on the body plan's dynamics constants
MATERIALS = {
    "m1_stiff":  dict(jump_gain=0.78, bounce=0.35, squash=0.35, bob=0.55, gait=0.88, run_speed=0.92, crouch=0.80, fall_g=1.15),
    "m2_firm":   dict(jump_gain=0.92, bounce=0.75, squash=0.75, bob=0.85, gait=0.96, run_speed=0.97, crouch=0.93, fall_g=1.05),
    "m3_soft":   dict(jump_gain=1.08, bounce=1.50, squash=1.45, bob=1.30, gait=1.04, run_speed=1.00, crouch=1.08, fall_g=0.95),
    "m4_bouncy": dict(jump_gain=1.22, bounce=2.30, squash=2.00, bob=1.75, gait=1.12, run_speed=1.03, crouch=1.20, fall_g=0.86),
}
MATS = list(MATERIALS)


def dynamics(morph, material):
    D = dict(MORPH[morph])
    for k, f in MATERIALS[material].items():
        D[k] = D[k] * f
    return D


def characters():
    out = []
    for i, m in enumerate(MORPHS):
        for s in SHAPES:
            for mat in MATS:
                for a in (0, 1):
                    pal = v1.PALETTES[i] if a == 0 else v1.PALETTES[(i + 3) % 6]
                    out.append(dict(character_id=f"{m}_{s}_{mat.split('_')[0]}_a{a + 1}", morphology=m, shape=s,
                                    material=mat, appearance=f"a{a + 1}", fill=pal,
                                    pattern="plain" if a == 0 else "spots",
                                    eye=(30, 30, 40) if a == 0 else (40, 60, 140),
                                    look_id=f"{m}_{s}_a{a + 1}",          # twins share look_id
                                    motion_id=f"{m}_{s}_{mat}"))           # colour pairs share motion_id
    return out


def sample_intents(action, n, seed=0):
    """Same intents for every character. Adds onset (1-4 standing frames). Start positions leave room
    for the fastest material on the fastest body plan, so no character leaves the frame."""
    rng = np.random.default_rng(1000 * ACTIONS.index(action) + seed)
    max_speed = max(d["run_speed"] for d in MORPH.values()) * max(m["run_speed"] for m in MATERIALS.values())
    max_run = max_speed * (ACT_T - 1)
    out = []
    for k in range(n):
        e = float(rng.uniform(0.6, 1.0)); d = int(rng.choice([-1, 1]))
        onset = int(rng.integers(1, 5))
        if action == "run":
            # the longest body (quadruped s2) reaches 37 px behind and ahead of its centre; keep 3-4 px clear
            lo, hi = 40, W - 41 - max_run * e
            x0 = float(rng.uniform(lo, max(lo, hi)))
            x0 = x0 if d > 0 else W - x0
        else:
            x0 = float(rng.uniform(46, W - 46))
        out.append(dict(intent_id=k, effort=round(e, 4), direction=d, x0=round(x0, 2), onset=onset))
    return out


def states(action, intent, morph, material):
    """Per-frame state: `onset` standing frames, then the 12-frame action, then holds to 16 frames."""
    D = dynamics(morph, material)
    saved = v1.MORPH[morph]
    v1.MORPH[morph] = D                      # reuse v1's action scripts with this character's dynamics
    try:
        S = v1.states(action, intent, morph)
    finally:
        v1.MORPH[morph] = saved
    stand = dict(x=intent["x0"], y=0.0, fs=float(intent["direction"]), phase=0.0, v=0.0, c=0.0, sq=0.0, f=0.0)
    on = intent["onset"]
    full = [dict(stand) for _ in range(on)] + S
    full += [dict(S[-1]) for _ in range(T - len(full))]
    return full[:T]


class ShapePen(v1.Pen):
    """v1's pen with the character's shape (length and height scale) applied in local coordinates."""
    def __init__(self, draw, s, kx, ky):
        super().__init__(draw, s); self.kx, self.ky = kx, ky

    def P(self, lx, ly):
        return super().P(lx * self.kx, ly * self.ky)


def _canvas():
    img = Image.new("RGB", (W * SS, W * SS), v1.BG)
    ImageDraw.Draw(img).line([(0, GROUND * SS + SS), (W * SS, GROUND * SS + SS)], fill=v1.GROUND_COL, width=SS)
    return img


def render_frame(S, t, ch):
    img = _canvas()
    kx, ky = SHAPES[ch["shape"]]
    v1.DRAW[ch["morphology"]](ShapePen(ImageDraw.Draw(img), S[t], kx, ky), S[t], ch)
    return img.resize((W, W), Image.LANCZOS)


def render_clip(ch, action, intent, size=64):
    """Clip as uint8 grey array (T, size, size): body dark on light background, as rendered."""
    S = states(action, intent, ch["morphology"], ch["material"])
    frames = [np.asarray(render_frame(S, t, ch).convert("L").resize((size, size), Image.LANCZOS)) for t in range(T)]
    return np.stack(frames), S
