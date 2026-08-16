import numpy as np


class EnvGeometryHelper:
    def __init__(self, obstacles, bounds, gate):
        self.obstacles = obstacles
        self.bounds = bounds         # (xmin, ymin, xmax, ymax)
        self.gate = gate             # (left_post, right_post, normal)

    def ray_cast(self, p, bearing, d_max):
        d = np.array([np.cos(bearing), np.sin(bearing)])
        best_t = d_max
        for c, rad in self.obstacles:
            t = ray_circle(p, d, c, rad)
            if t is not None and t < best_t:
                best_t = t
        t_wall = ray_box(p, d, self.bounds)
        if t_wall is not None and t_wall < best_t:
            best_t = t_wall
        if best_t >= d_max:
            return None
        return p + best_t * d, best_t

    def check_collision(self, p):
        x, y = p
        xmin, ymin, xmax, ymax = self.bounds
        if x < xmin or x > xmax or y < ymin or y > ymax:
            return True
        for c, rad in self.obstacles:
            dist = np.sqrt((p[0] - c[0])**2 + (p[1] - c[1])**2)
            if dist <= rad:
                return True
        return False

    def crossed_gate(self, p_prev, p_cur):
        # Crossed only if the step intersects the gate and moves the right way through it.
        a, b, normal = self.gate
        if not segments_cross(p_prev, p_cur, a, b):
            return False
        return np.dot(p_cur - p_prev, normal) > 0


def ray_circle(p, d, c, rad):
    # Smallest positive t with |p + t d - c| = rad (d is a unit vector, so a = 1).
    f = p - c
    b = 2 * np.dot(f, d)
    cc = np.dot(f, f) - rad * rad
    disc = b * b - 4 * cc
    if disc < 0:
        return None
    sq = np.sqrt(disc)
    t1 = (-b - sq) / 2
    t2 = (-b + sq) / 2
    if t1 > 0:
        return t1
    if t2 > 0:
        return t2
    return None


def ray_box(p, d, bounds):
    # Distance from a point inside the box to the nearest wall along d.
    xmin, ymin, xmax, ymax = bounds
    best_t = None
    if d[0] > 0:
        t = (xmax - p[0]) / d[0]
    elif d[0] < 0:
        t = (xmin - p[0]) / d[0]
    else:
        t = None
    if t is not None and t > 0:
        best_t = t
    if d[1] > 0:
        t = (ymax - p[1]) / d[1]
    elif d[1] < 0:
        t = (ymin - p[1]) / d[1]
    else:
        t = None
    if t is not None and t > 0:
        if best_t is None or t < best_t:
            best_t = t
    return best_t


def segments_cross(p1, p2, p3, p4):
    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def ccw(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
