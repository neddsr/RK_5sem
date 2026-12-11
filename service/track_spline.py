# -*- coding: utf-8 -*-
"""
Единая геометрия трассы.

Замкнутая осевая линия кольцевой трассы задана опорными точками и строится
периодическим сплайном Катмулла-Рома. Один и тот же модуль используется:
  * nn_generate_landscape.py — чтобы построить полотно дороги ровно по осевой;
  * nn_generate_timeline.py  — чтобы траектория центра машины совпала с дорогой.

Координаты: X и Z — плоскость земли, Y — вверх, единицы — "метры" сцены
(длина машины масштабирована до 4.2).
"""
import math
import numpy as np

# Опорные точки осевой линии (обход против часовой стрелки, вид сверху, оси X вправо, Z вниз)
TRACK_POINTS = np.array([
    [   0.0, -190.0],
    [ 135.0, -175.0],
    [ 205.0,  -85.0],
    [ 195.0,   25.0],
    [ 130.0,  115.0],
    [  30.0,  150.0],
    [ -75.0,  130.0],
    [-160.0,   55.0],
    [-200.0,  -45.0],
    [-130.0, -160.0],
], dtype=np.float64)

ROAD_HALF_WIDTH = 5.5      # половина ширины асфальта
TABLE_N = 4096             # число выборок таблицы сплайна

_P = None    # (TABLE_N, 3) точки осевой
_S = None    # (TABLE_N+1,) накопленная длина
_LENGTH = None


def _build_table():
    global _P, _S, _LENGTH
    if _P is not None:
        return
    pts = TRACK_POINTS
    n = len(pts)
    samples = np.empty((TABLE_N, 3))
    # периодический сплайн Катмулла-Рома по сегментам
    for k in range(TABLE_N):
        t = k / TABLE_N * n
        i = int(t) % n
        u = t - int(t)
        p0 = pts[(i - 1) % n]; p1 = pts[i]
        p2 = pts[(i + 1) % n]; p3 = pts[(i + 2) % n]
        u2, u3 = u * u, u * u * u
        # классические коэффициенты Катмулла-Рома
        x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * u +
                   (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * u2 +
                   (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * u3)
        z = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * u +
                   (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * u2 +
                   (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * u3)
        samples[k] = (x, 0.0, z)
    _P = samples
    d = np.diff(samples, axis=0)
    seg = np.hypot(d[:, 0], d[:, 2])
    close = np.hypot(samples[0, 0] - samples[-1, 0], samples[0, 2] - samples[-1, 2])
    _S = np.concatenate([[0.0], np.cumsum(seg), [np.cumsum(seg)[-1] + close]])
    _LENGTH = float(_S[-1])


def length():
    _build_table()
    return _LENGTH


def pos_at(s):
    """Точка осевой при пройденном пути s (с заворотом по кольцу)."""
    _build_table()
    s = s % _LENGTH
    i = int(np.searchsorted(_S, s, side="right") - 1)
    i = min(max(i, 0), TABLE_N - 1)
    s0, s1 = _S[i], _S[i + 1]
    u = (s - s0) / max(s1 - s0, 1e-9)
    a = _P[i]
    b = _P[(i + 1) % TABLE_N]
    return np.array([a[0] + (b[0] - a[0]) * u,
                     0.0,
                     a[2] + (b[2] - a[2]) * u])


def tangent_at(s):
    """Единичный касательный вектор (в плоскости XZ)."""
    eps = 0.5
    a = pos_at(s - eps)
    b = pos_at(s + eps)
    d = b - a
    n = math.hypot(d[0], d[2])
    return np.array([d[0] / n, 0.0, d[2] / n])


def yaw_at(s):
    """Курс машины: угол рыскания (рад), 0 соответствует направлению +X.
    Поворот рыскания выполняется матрицей Ry(yaw): Ry*(1,0,0) = (cos, 0, -sin)."""
    t = tangent_at(s)
    return math.atan2(-t[2], t[0])


def curvature_at(s):
    """Знаковая кривизна (1/м): d(yaw)/ds. Положительна на левых поворотах."""
    ds = 4.0
    y1 = yaw_at(s - ds)
    y2 = yaw_at(s + ds)
    dy = (y2 - y1 + math.pi) % (2 * math.pi) - math.pi
    return dy / (2 * ds)
