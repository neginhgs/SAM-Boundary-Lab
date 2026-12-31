import math
import numpy as np

def clip_box(box, width, height):
    x0, y0, x1, y1 = map(float, box)
    x0 = min(max(math.floor(x0), 0), width - 1)
    y0 = min(max(math.floor(y0), 0), height - 1)
    x1 = min(max(math.ceil(x1), x0 + 1), width)
    y1 = min(max(math.ceil(y1), y0 + 1), height)
    return (x0, y0, x1, y1)

def expand_box(box, fraction, width, height):
    x0, y0, x1, y1 = box
    dx, dy = (x1-x0)*fraction, (y1-y0)*fraction
    return clip_box((x0-dx, y0-dy, x1+dx, y1+dy), width, height)

def jitter_box(box, fraction, width, height, seed):
    if fraction == 0:
        return tuple(box)
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    delta = rng.uniform(-1, 1, 4) * fraction * np.array([x1-x0,y1-y0,x1-x0,y1-y0])
    return clip_box(np.array(box)+delta, width, height)

def restore_mask(mask, crop, shape):
    x0,y0,x1,y1 = crop
    if mask.shape != (y1-y0,x1-x0):
        raise ValueError("Mask shape does not match crop")
    out = np.zeros(shape, dtype=bool)
    out[y0:y1,x0:x1] = mask
    return out
