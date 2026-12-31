import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

def boundary(mask):
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask, border_value=0)

def ratio(n, d, empty=0.0):
    return float(n/d) if d else float(empty)

def scores(pred, gt, tolerance_fraction=0.005):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape or p.ndim != 2:
        raise ValueError("Expected equally shaped 2-D masks")
    tp = np.count_nonzero(p & g)
    fp = np.count_nonzero(p & ~g)
    fn = np.count_nonzero(~p & g)
    pb, gb = boundary(p), boundary(g)
    tol = max(1.0, np.hypot(*p.shape)*tolerance_fraction)
    if pb.any() and gb.any():
        bp = ratio(np.count_nonzero(pb & (distance_transform_edt(~gb) <= tol)), pb.sum())
        br = ratio(np.count_nonzero(gb & (distance_transform_edt(~pb) <= tol)), gb.sum())
        bf = ratio(2*bp*br, bp+br)
    else:
        bf = float(not pb.any() and not gb.any())
    return dict(iou=ratio(tp,tp+fp+fn,1), dice=ratio(2*tp,2*tp+fp+fn,1),
                boundary_f=bf, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                pixel_accuracy=ratio(p.size-fp-fn,p.size))
