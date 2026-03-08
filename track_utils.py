import numpy as np
from config import W, H, PANEL_W

# ----------------------------
# Suavizado / cierre / fit
# ----------------------------
def chaikin_smooth(points: np.ndarray, iters=1) -> np.ndarray:
    pts = points.copy()
    for _ in range(iters):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = np.array(new_pts, dtype=np.float64)
    return pts

def close_loop(points: np.ndarray) -> np.ndarray:
    if np.linalg.norm(points[0] - points[-1]) > 1e-6:
        points = np.vstack([points, points[0]])
    return points

def fit_to_screen(points: np.ndarray, margin=70) -> np.ndarray:
    pts = points.copy()
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    size = mx - mn
    size[size < 1e-9] = 1.0

    usable_w = W - PANEL_W
    target_w = usable_w - 2 * margin
    target_h = H - 2 * margin
    scale = min(target_w / size[0], target_h / size[1])

    pts = (pts - mn) * scale
    mn2 = pts.min(axis=0)
    mx2 = pts.max(axis=0)
    center = (mn2 + mx2) / 2

    pts = pts - center + np.array([usable_w / 2, H / 2])
    return pts

# ----------------------------
# Geometría de pista
# ----------------------------
def build_track(centerline: np.ndarray):
    segs = centerline[1:] - centerline[:-1]
    lens = np.linalg.norm(segs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    return segs, lens, cum, total

def tangent_at(idx_seg: int, segs):
    v = segs[idx_seg]
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([1.0, 0.0])
    return v / n

def angle_of(v):
    return float(np.arctan2(v[1], v[0]))

def nearest_on_polyline(p: np.ndarray, centerline, segs, lens, cum):
    best_d2 = 1e30
    best = None
    for i in range(len(segs)):
        a = centerline[i]
        v = segs[i]
        vv = float(v @ v)
        if vv < 1e-9:
            continue
        t = float(((p - a) @ v) / vv)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        c = a + t * v
        d2 = float(((p - c) @ (p - c)))
        if d2 < best_d2:
            best_d2 = d2
            s_along = float(cum[i] + t * lens[i])
            best = (i, t, c, np.sqrt(best_d2), s_along)
    return best

def point_at_s(centerline, segs, lens, cum, s_target):
    j = int(np.searchsorted(cum, s_target, side="right") - 1)
    j = max(0, min(j, len(segs) - 1))
    local = (s_target - cum[j]) / (lens[j] + 1e-9)
    local = float(np.clip(local, 0.0, 1.0))
    a = centerline[j]
    b = centerline[j + 1]
    p = a + (b - a) * local
    return j, local, p

# ============================================================
# ✅ Detector robusto de self-intersection
# (FIX: ignora segmentos casi-cero)
# ============================================================
def _orient(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

def _on_segment(a, b, p, eps=1e-9):
    return (min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps and
            min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)

def _segments_intersect(a, b, c, d, eps=1e-9):
    # ✅ ignora segmentos degenerados
    if np.linalg.norm(a - b) < 1e-8 or np.linalg.norm(c - d) < 1e-8:
        return False

    # ignora si comparten endpoint (normal en polilíneas)
    if (np.linalg.norm(a-c) < 1e-6 or np.linalg.norm(a-d) < 1e-6 or
        np.linalg.norm(b-c) < 1e-6 or np.linalg.norm(b-d) < 1e-6):
        return False

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)

    # caso general
    if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (o3 > eps and o4 < -eps or o3 < -eps and o4 > eps):
        return True

    # colineales / casi colineales: tratarlos como NO cruce (solo contacto)
    if abs(o1) <= eps and _on_segment(a, b, c, eps): return False
    if abs(o2) <= eps and _on_segment(a, b, d, eps): return False
    if abs(o3) <= eps and _on_segment(c, d, a, eps): return False
    if abs(o4) <= eps and _on_segment(c, d, b, eps): return False

    return False

def has_self_intersections(poly: np.ndarray) -> bool:
    # poly debe estar cerrada (último = primero)
    n = len(poly) - 1
    for i in range(n):
        a = poly[i]
        b = poly[i + 1]
        if np.linalg.norm(a - b) < 1e-8:
            continue
        for j in range(i + 2, n):
            # saltar vecinos y el cierre
            if i == 0 and j == n - 1:
                continue
            c = poly[j]
            d = poly[j + 1]
            if np.linalg.norm(c - d) < 1e-8:
                continue
            if _segments_intersect(a, b, c, d):
                return True
    return False

def max_turn_deg(poly: np.ndarray) -> float:
    v = poly[1:] - poly[:-1]
    ang = np.arctan2(v[:, 1], v[:, 0])
    ang = np.unwrap(ang)
    if len(ang) < 3:
        return 0.0
    d = np.abs(np.diff(ang))
    return float(np.rad2deg(np.max(d)))

def min_segment_length(poly: np.ndarray) -> float:
    v = poly[1:] - poly[:-1]
    lens = np.linalg.norm(v, axis=1)
    lens = lens[lens > 1e-9]
    return float(np.min(lens)) if len(lens) else 0.0

def is_track_ok(center: np.ndarray,
                max_turn_allowed_deg=60.0,
                min_seg_len_allowed=6.0):
    if has_self_intersections(center):
        return False, "self_intersection"
    if max_turn_deg(center) > max_turn_allowed_deg:
        return False, "too_sharp_turn"
    if min_segment_length(center) < min_seg_len_allowed:
        return False, "too_short_segments"
    return True, "ok"

# ============================================================
# ✅ Selector de meta en recta (evita quiebres)
# ============================================================
def find_best_finish_run(segs, lens, angle_deg_tol=10.0, min_len=160.0, max_turn_deg=12.0):
    ang = np.arctan2(segs[:, 1], segs[:, 0])
    ang = np.unwrap(ang)

    tol = np.deg2rad(angle_deg_tol)
    max_turn = np.deg2rad(max_turn_deg)

    n = len(segs)
    k = int(np.argmax(lens))
    best_score = -1e18
    best = (k, k + 1)

    i = 0
    while i < n:
        i0 = i
        base = ang[i]
        run_len = lens[i]
        i += 1

        while i < n and abs(ang[i] - base) <= tol:
            run_len += lens[i]
            i += 1

        i1 = i
        if run_len < min_len:
            continue

        ok = True
        for kk in range(i0, i1 - 1):
            if abs(ang[kk + 1] - ang[kk]) > max_turn:
                ok = False
                break

        if ok and i0 - 1 >= 0 and abs(ang[i0] - ang[i0 - 1]) > max_turn:
            ok = False
        if ok and i1 < n and abs(ang[i1] - ang[i1 - 1]) > max_turn:
            ok = False

        if not ok:
            continue

        span = float(np.max(ang[i0:i1]) - np.min(ang[i0:i1]))
        score = run_len - (span * 80.0)

        if score > best_score:
            best_score = score
            best = (i0, i1)

    return best