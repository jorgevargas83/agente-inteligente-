import numpy as np
from config import *
from neural import TinyNN
from track_utils import nearest_on_polyline, tangent_at, angle_of, point_at_s

class Car:
    def __init__(self, genome, track):
        self.brain = TinyNN(genome=genome)
        self.genome = genome
        self.track = track
        self.reset()

    def reset(self):
        centerline = self.track["center"]
        segs = self.track["segs"]
        lens = self.track["lens"]
        cum = self.track["cum"]

        i0, i1 = self.track["finish_run"]
        s_mid = 0.5 * (cum[i0] + cum[i1])

        j, local, mid = point_at_s(centerline, segs, lens, cum, s_mid)
        a = centerline[j]
        b = centerline[j+1]
        d = b - a
        d = d / (np.linalg.norm(d) + 1e-9)
        n = np.array([-d[1], d[0]])

        off = rng.normal(0, TRACK_HALF_WIDTH * 0.12)
        self.pos = (mid + d * 15.0 + n * off).astype(np.float64)
        self.theta = angle_of(d)

        self.alive = True
        self.steps = 0
        self.prev_s = nearest_on_polyline(self.pos, centerline, segs, lens, cum)[4]
        self.best_progress = 0.0
        self.wrong_way_frames = 0
        self.fitness = 0.0

    def sense(self):
        centerline = self.track["center"]
        segs = self.track["segs"]
        lens = self.track["lens"]
        cum = self.track["cum"]
        track_len = self.track["len"]

        idx, t, c, dist, s = nearest_on_polyline(self.pos, centerline, segs, lens, cum)
        tan = tangent_at(idx, segs)
        track_theta = angle_of(tan)

        rel = self.pos - c
        cross = tan[0]*rel[1] - tan[1]*rel[0]
        lateral_signed = np.sign(cross) * dist

        dtheta = self.theta - track_theta
        dtheta = (dtheta + np.pi) % (2*np.pi) - np.pi

        look = 90.0
        s2 = (s + look) % track_len
        j = int(np.searchsorted(cum, s2, side="right") - 1)
        j = max(0, min(j, len(segs)-1))
        local = (s2 - cum[j]) / (lens[j] + 1e-9)
        local = float(np.clip(local, 0.0, 1.0))
        tan2 = tangent_at(j, segs)
        dtheta2 = self.theta - angle_of(tan2)
        dtheta2 = (dtheta2 + np.pi) % (2*np.pi) - np.pi

        x = np.array([
            lateral_signed / TRACK_HALF_WIDTH,
            np.sin(dtheta),
            np.cos(dtheta),
            dist / TRACK_HALF_WIDTH,
            np.sin(dtheta2),
            np.cos(dtheta2),
            (s / track_len) * 2 - 1,
        ], dtype=np.float64)

        return np.clip(x, -5, 5), dist, s

    def step(self):
        if not self.alive:
            return

        track_len = self.track["len"]
        x_in, dist, s = self.sense()

        steer = float(self.brain.forward(x_in)[0])
        steer = np.clip(steer, -1, 1) * MAX_STEER

        self.theta += steer
        v = np.array([np.cos(self.theta), np.sin(self.theta)], dtype=np.float64)
        self.pos = self.pos + v * SPEED
        self.steps += 1

        # fuera de pista
        if dist > TRACK_HALF_WIDTH:
            self.alive = False
            return

        # anti contravía
        ds = s - self.prev_s
        if ds < -track_len * 0.5:
            ds += track_len
        elif ds > track_len * 0.5:
            ds -= track_len
        self.prev_s = s

        if ds < WRONG_WAY_DS_THRESHOLD:
            self.wrong_way_frames += 1
        else:
            self.wrong_way_frames = max(0, self.wrong_way_frames - 1)

        if self.wrong_way_frames > WRONG_WAY_FRAMES_LIMIT:
            self.alive = False
            return

        if ds > 0:
            self.best_progress += ds

        heading_penalty = 0.0
        if x_in[2] < 0:
            heading_penalty = 25.0 * (-x_in[2])

        self.fitness = self.best_progress - (dist * 0.35) - heading_penalty