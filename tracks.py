from tracks_data import TRACKS_RAW
from track_utils import (
    close_loop, chaikin_smooth, fit_to_screen, build_track,
    is_track_ok, find_best_finish_run
)

def make_track(name: str):
    if name not in TRACKS_RAW:
        raise ValueError(f"Pista '{name}' no existe en TRACKS_RAW")

    # Puntos en coordenadas "raw"
    raw = TRACKS_RAW[name].astype(float)

    # ============================================================
    # ✅ FIX CLAVE:
    # NO aplicar Chaikin sobre una polilínea cerrada (último=primero)
    # porque crea puntos duplicados/casi duplicados y puede disparar
    # self_intersection.
    #
    # Entonces:
    # 1) Si viene cerrada, la abrimos (quitamos el último punto si es igual al primero)
    # 2) Suavizamos
    # 3) Cerramos de nuevo
    # ============================================================

    # 1) abrir si ya venía cerrada
    if len(raw) >= 2 and ((raw[0] - raw[-1])**2).sum() < 1e-12:
        raw_open = raw[:-1]
    else:
        raw_open = raw

    # 2) suavizado (Daytona: 0 o 1)
    # Daytona ya viene suave; con 0 es más seguro.
    iters = 0 if name == "DAYTONA_TRI_OVAL" else 1
    if iters > 0:
        raw_open = chaikin_smooth(raw_open, iters=iters)

    # 3) cerrar
    raw = close_loop(raw_open)

    # Fit a pantalla
    center = fit_to_screen(raw, margin=80)

    # Validación
    ok, reason = is_track_ok(
        center,
        max_turn_allowed_deg=75.0,   # tolerante
        min_seg_len_allowed=4.0
    )
    if not ok:
        raise RuntimeError(f"Pista inválida ({name}): {reason}. No se puede usar.")

    # Construir geometría de track
    segs, lens, cum, total = build_track(center)

    # Meta en recta estable
    i0, i1 = find_best_finish_run(
        segs, lens,
        angle_deg_tol=12.0,
        min_len=180.0,
        max_turn_deg=14.0
    )

    return {
        "name": name,
        "center": center,
        "segs": segs,
        "lens": lens,
        "cum": cum,
        "len": total,
        "finish_run": (i0, i1),
    }