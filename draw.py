import pygame
import numpy as np
from config import *
from track_utils import point_at_s

def draw_finish_line(screen, track):
    centerline = track["center"]
    segs = track["segs"]
    lens = track["lens"]
    cum = track["cum"]
    i0, i1 = track["finish_run"]

    s_mid = 0.5 * (cum[i0] + cum[i1])
    j, local, mid = point_at_s(centerline, segs, lens, cum, s_mid)

    a = centerline[j]
    b = centerline[j+1]
    v = b - a
    nrm = np.linalg.norm(v)
    if nrm < 1e-9:
        return
    t = v / nrm
    n = np.array([-t[1], t[0]])

    pL = mid + n * (TRACK_HALF_WIDTH + 8)
    pR = mid - n * (TRACK_HALF_WIDTH + 8)

    squares = 14
    for k in range(squares):
        alpha = k / squares
        beta = (k + 1) / squares
        q1 = pL*(1-alpha) + pR*alpha
        q2 = pL*(1-beta) + pR*beta
        color = (245,245,245) if k % 2 == 0 else (30,30,30)
        pygame.draw.line(screen, color, q1.astype(int), q2.astype(int), 6)

    font = pygame.font.SysFont("consolas", 18)
    text = font.render("META", True, (255, 220, 120))
    screen.blit(text, (int(mid[0]-25), int(mid[1]-48)))

def draw_track(screen, track):
    centerline = track["center"]

    left = []
    right = []
    for i in range(len(centerline)-1):
        a = centerline[i]
        b = centerline[i+1]
        v = b - a
        nrm = np.linalg.norm(v)
        if nrm < 1e-9:
            continue
        t = v / nrm
        n = np.array([-t[1], t[0]])
        left.append((a + n*TRACK_HALF_WIDTH).astype(int))
        right.append((a - n*TRACK_HALF_WIDTH).astype(int))

    if len(left) > 2:
        pygame.draw.lines(screen, WHITE, False, left, 4)
        pygame.draw.lines(screen, WHITE, False, right, 4)

    pygame.draw.lines(screen, (80, 80, 80), False, centerline.astype(int).tolist(), 1)
    draw_finish_line(screen, track)

def draw_car(screen, car, is_leader=False):
    if not car.alive:
        pygame.draw.circle(screen, RED, car.pos.astype(int), 3)
        return

    L = 10 if not is_leader else 14
    Wc = 6 if not is_leader else 8

    p0 = np.array([L, 0.0])
    p1 = np.array([-L*0.7, -Wc])
    p2 = np.array([-L*0.7, Wc])

    c = np.cos(car.theta)
    s = np.sin(car.theta)
    R = np.array([[c, -s], [s, c]])

    P0 = (R @ p0) + car.pos
    P1 = (R @ p1) + car.pos
    P2 = (R @ p2) + car.pos

    color = GOLD if is_leader else BOT
    pygame.draw.polygon(screen, color, [P0.astype(int), P1.astype(int), P2.astype(int)])