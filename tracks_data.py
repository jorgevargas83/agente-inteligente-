import numpy as np
import math

def make_daytona_trioval(n=480, R=260.0, straight=500.0):
    """
    Versión estable tipo Daytona (oval) SIN auto-intersecciones.
    """

    n1 = n // 4
    n2 = n // 4
    n3 = n // 4
    n4 = n - (n1 + n2 + n3)

    pts = []

    # Recta inferior
    x0 = -straight/2
    x1 =  straight/2
    y  = -R
    for t in np.linspace(0, 1, n1, endpoint=False):
        pts.append((x0 + (x1 - x0) * t, y))

    # Curva derecha
    cx, cy = straight/2, 0.0
    for a in np.linspace(-math.pi/2, math.pi/2, n2, endpoint=False):
        pts.append((cx + R * math.cos(a), cy + R * math.sin(a)))

    # Recta superior
    y = R
    for t in np.linspace(0, 1, n3, endpoint=False):
        pts.append((x1 + (x0 - x1) * t, y))

    # Curva izquierda
    cx = -straight/2
    for a in np.linspace(math.pi/2, 3*math.pi/2, n4, endpoint=False):
        pts.append((cx + R * math.cos(a), cy + R * math.sin(a)))

    pts = np.array(pts, dtype=np.float32)

    # Cerrar pista
    pts = np.vstack([pts, pts[0]])

    return pts


# ===============================
# PISTAS DISPONIBLES
# ===============================

TRACKS_RAW = {
    "DAYTONA_TRI_OVAL": make_daytona_trioval(),
}

# 🔥 ESTO ERA LO QUE FALTABA
TRACK_ORDER = list(TRACKS_RAW.keys())