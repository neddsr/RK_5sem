# -*- coding: utf-8 -*-
"""
ШАГ 1 (данные от нейросети): генерация ландшафта для BMW M3 GTR.

Нейросети было поручено придумать ландшафт, подходящий выбранной модели
(гоночный автомобиль), и сохранить его в obj-файле. Сгенерированная сцена:

  * кольцевая гоночная трасса с асфальтовым полотном, белой разметкой,
    прерывистой осевой линией, красно-белыми поребриками на поворотах;
  * стартовая арка и шахматная линия старта/финиша;
  * трибуны вдоль главной прямой;
  * жёлтые маркеры огней по краям трассы (как в примере преподавателя);
  * низкополигональные деревья и кольцо гор на горизонте;
  * плоский газон, разбитый на чередующиеся квадранты.

Форма трассы берётся из общего модуля track_spline.py — поэтому центр
машины из timeline.json всегда едет ровно по асфальту.

Запуск:  python service/nn_generate_landscape.py
Результат: data/landscape.obj (ландшафт нужен рендеру в src/)
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track_spline as ts

SEGS = 160                      # число сегментов полотна
GROUND_HALF = 720.0             # половина размера газона
GROUND_GRID = 24                # квадрантов газона в каждой оси
Y_ROAD, Y_KERB, Y_LINE, Y_START = 0.05, 0.07, 0.09, 0.10
KERB_OUT = 1.2                  # ширина поребрика
DASH_EVERY = 2                  # пунктир через один сегмент

verts = []      # список (x, y, z)
faces = []      # (материал, [индексы])


def _vid(p):
    verts.append((float(p[0]), float(p[1]), float(p[2])))
    return len(verts)


def add_face(mat, pts):
    faces.append((mat, [_vid(p) for p in pts]))


def add_quad(mat, p0, p1, p2, p3):
    add_face(mat, [p0, p1, p2, p3])


def add_tri(mat, p0, p1, p2):
    add_face(mat, [p0, p1, p2])


def frame_at(s):
    """Локальный базис в точке осевой: (центр, нормаль n влево, касательная t)."""
    c = ts.pos_at(s)
    t = ts.tangent_at(s)
    n = np.array([t[2], 0.0, -t[0]])   # поворот касательной на -90° вокруг Y
    return c, n, t


def local_quad(s, a0, a1, y, b0, b1, mat):
    """Четырёхугольник в локальных координатах трассы: a — поперёк, b — вдоль.
    Обход вершин против часовой при взгляде сверху -> нормаль вверх."""
    c, n, t = frame_at(s)
    p = lambda a, b: c + n * a + t * b + np.array([0.0, y, 0.0])
    add_quad(mat, p(a0, b0), p(a0, b1), p(a1, b1), p(a1, b0))


def local_box(s, a0, a1, y0, y1, b0, b1, mat):
    """Параллелепипед в локальных координатах трассы (6 граней)."""
    c, n, t = frame_at(s)
    P = lambda a, y, b: tuple(c + n * a + t * b + np.array([0.0, y, 0.0]))
    p000, p100 = P(a0, y0, b0), P(a1, y0, b0)
    p010, p110 = P(a0, y1, b0), P(a1, y1, b0)
    p001, p101 = P(a0, y0, b1), P(a1, y0, b1)
    p011, p111 = P(a0, y1, b1), P(a1, y1, b1)
    add_quad(mat, p000, p100, p101, p001)   # низ — нормаль вниз (наружу)
    add_quad(mat, p010, p011, p111, p110)   # верх — нормаль вверх (наружу)
    add_quad(mat, p000, p001, p011, p010)   # стенка a0 — нормаль в сторону -a (наружу)
    add_quad(mat, p100, p110, p111, p101)   # стенка a1 — нормаль в сторону +a (наружу)
    add_quad(mat, p000, p100, p110, p010)   # стенка b0 — нормаль в сторону -b (наружу)
    add_quad(mat, p001, p011, p111, p101)   # стенка b1 — нормаль в сторону +b (наружу)


def cone(mat, base_c, base_r, apex, sides, with_base):
    """Конус: боковая поверхность (+ днище-веер по желанию)."""
    apex_i = None
    ring = []
    for k in range(sides):
        ang = 2 * math.pi * k / sides
        ring.append(tuple(base_c + np.array([base_r * math.cos(ang), 0.0, base_r * math.sin(ang)])))
    for k in range(sides):
        # обход ring[k+1] -> ring[k] -> вершина: нормаль наружу от конуса
        add_tri(mat, [ring[(k + 1) % sides][0], ring[(k + 1) % sides][1], ring[(k + 1) % sides][2]],
                      [ring[k][0], ring[k][1], ring[k][2]],
                      [apex[0], apex[1], apex[2]])
    if with_base:
        center = _vid((base_c[0], base_c[1], base_c[2]))
        rk = [_vid(p) for p in ring]
        for k in range(sides):
            faces.append((mat, [center, rk[(k + 1) % sides], rk[k]]))


def cylinder(mat, c, r, y0, y1, sides):
    """Вертикальный цилиндр (без крышек)."""
    ring0, ring1 = [], []
    for k in range(sides):
        ang = 2 * math.pi * k / sides
        x, z = c[0] + r * math.cos(ang), c[2] + r * math.sin(ang)
        ring0.append(_vid((x, y0, z)))
        ring1.append(_vid((x, y1, z)))
    for k in range(sides):
        j = (k + 1) % sides
        faces.append((mat, [ring0[k], ring1[k], ring1[j], ring0[j]]))


def build_road():
    hw = ts.ROAD_HALF_WIDTH
    L = ts.length()
    for i in range(SEGS):
        s0, s1 = L * i / SEGS, L * (i + 1) / SEGS
        # асфальт
        local_quad(s0, -hw, hw, Y_ROAD, 0.0, s1 - s0, "asphalt")
        # сплошные белые линии у краёв
        for side in (-1, 1):
            a = side * (hw - 0.55)
            local_quad(s0, a - 0.18, a + 0.18, Y_LINE, 0.0, s1 - s0, "line_white")
        # прерывистая осевая
        if i % DASH_EVERY == 0:
            local_quad(s0, -0.16, 0.16, Y_LINE, 0.0, (s1 - s0) * 0.5, "line_white")
        # поребрики на заметных поворотах
        if abs(ts.curvature_at((s0 + s1) / 2)) > 0.006:
            mat = "kerb_red" if (i // 2) % 2 == 0 else "kerb_white"
            for side in (-1, 1):
                a = side * hw
                local_quad(s0, min(a, a + side * KERB_OUT), max(a, a + side * KERB_OUT),
                           Y_KERB, 0.0, s1 - s0, mat)


def build_start_and_arch():
    L = ts.length()
    hw = ts.ROAD_HALF_WIDTH
    seg = L / SEGS
    # шахматная линия старта: 2 ряда по 8 клеток поперёк дороги
    for row in range(2):
        for col in range(8):
            a0 = -hw + 2 * hw * col / 8
            a1 = -hw + 2 * hw * (col + 1) / 8
            b0 = 0.4 * row
            b1 = b0 + 0.4
            mat = "checker_b" if (row + col) % 2 == 0 else "checker_w"
            local_quad(0.0, a0, a1, Y_START, b0, b1, mat)
    # стартовая арка
    local_box(0.0, hw + 1.6, hw + 2.8, 0.0, 6.4, -0.7, 0.7, "arch")
    local_box(0.0, -hw - 2.8, -hw - 1.6, 0.0, 6.4, -0.7, 0.7, "arch")
    local_box(0.0, -hw - 2.8, hw + 2.8, 5.4, 6.8, -0.7, 0.7, "arch")


def build_stands():
    L = ts.length()
    hw = ts.ROAD_HALF_WIDTH
    for k, s in enumerate((L * 0.52, L * 0.56, L * 0.48)):
        side = 1 if k != 2 else -1
        a0, a1 = side * (hw + 3.5), side * (hw + 15.0)
        local_box(s, min(a0, a1), max(a0, a1), 0.0, 3.2, -14.0, 14.0, "stand")
        local_box(s, min(a0, a1) - side, max(a0, a1) + side, 3.4, 4.3, -15.0, 15.0, "stand_roof")


def build_markers():
    hw = ts.ROAD_HALF_WIDTH
    L = ts.length()
    for i in range(0, SEGS, 10):
        s = L * i / SEGS
        for side in (-1, 1):
            a = side * (hw + 1.8)
            local_box(s, a - 0.18, a + 0.18, 0.0, 0.42, -0.18, 0.18, "marker_yellow")


def dist_to_axis(x, z, table):
    d = table[:, 0] - x
    d2 = table[:, 2] - z
    return float(np.min(np.hypot(d, d2)))


def build_trees():
    hw = ts.ROAD_HALF_WIDTH
    L = ts.length()
    axis = np.array([ts.pos_at(L * k / 500) for k in range(500)])
    rng = np.random.default_rng(7)
    planted = 0
    while planted < 46:
        x = rng.uniform(-330, 330)
        z = rng.uniform(-330, 330)
        if dist_to_axis(x, z, axis) < 12.0:
            continue
        r_h = rng.uniform(1.5, 2.4)      # радиус кроны
        h_c = rng.uniform(3.0, 4.6)      # высота кроны
        y_t = rng.uniform(1.1, 1.7)      # высота ствола
        mat = "tree_crown" if planted % 2 == 0 else "tree_crown2"
        cylinder("trunk", (x, 0, z), 0.24, 0.0, y_t, 6)
        cone(mat, (x, y_t, z), r_h, (x, y_t + h_c, z), 8, True)
        planted += 1


def build_mountains():
    """Кольцо гор на горизонте: конусы со случайным радиусом колец и наклонённой
    вершиной, чтобы силуэты не выглядели правильными пирамидами."""
    rng = np.random.default_rng(11)
    for k in range(14):
        ang = 2 * math.pi * k / 14 + rng.uniform(-0.08, 0.08)
        r = rng.uniform(470, 620)
        cx, cz = r * math.cos(ang), r * math.sin(ang)
        base_r = rng.uniform(65, 115)
        apex = (cx + rng.uniform(-0.18, 0.18) * base_r,
                rng.uniform(48, 95),
                cz + rng.uniform(-0.18, 0.18) * base_r)
        ring = []
        for j in range(16):
            a = 2 * math.pi * j / 16
            rr = base_r * rng.uniform(0.72, 1.18)
            ring.append(_vid((cx + rr * math.cos(a), 0.0, cz + rr * math.sin(a))))
        apex_i = _vid(apex)
        for j in range(16):
            faces.append(("mountain", [ring[(j + 1) % 16], ring[j], apex_i]))


def build_ground():
    step = 2 * GROUND_HALF / GROUND_GRID
    for i in range(GROUND_GRID):
        for j in range(GROUND_GRID):
            x0 = -GROUND_HALF + i * step
            z0 = -GROUND_HALF + j * step
            mat = "grass" if (i + j) % 2 == 0 else "grass_dark"
            add_quad(mat, (x0, 0, z0), (x0, 0, z0 + step),
                           (x0 + step, 0, z0 + step), (x0 + step, 0, z0))


def write_obj(path):
    order = ["grass", "grass_dark", "asphalt", "line_white", "kerb_red", "kerb_white",
             "checker_b", "checker_w", "arch", "stand", "stand_roof",
             "marker_yellow", "trunk", "tree_crown", "tree_crown2", "mountain"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Ландшафт: кольцевая гоночная трасса для BMW M3 GTR.\n")
        f.write("# Сгенерирован нейросетью (Z.ai GLM) по заданию п.2: подходящая сцена в OBJ.\n")
        f.write("# Единицы — метры сцены; ось Y — вверх; форма трассы = track_spline.py.\n")
        for x, y, z in verts:
            f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
        by_mat = {m: [] for m in order}
        for mat, idx in faces:
            by_mat.setdefault(mat, []).append(idx)
        for mat in order:
            fl = by_mat.get(mat)
            if not fl:
                continue
            f.write(f"g {mat}\nusemtl {mat}\n")
            for idx in fl:
                f.write("f " + " ".join(str(i) for i in idx) + "\n")
    n_tri = sum(len(ix) - 2 for _, ix in faces)
    return len(verts), len(faces), n_tri


def main():
    build_ground()
    build_road()
    build_start_and_arch()
    build_stands()
    build_markers()
    build_trees()
    build_mountains()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "landscape.obj")
    nv, nf, ntri = write_obj(out)
    print(f"landscape.obj: вершин {nv}, полигонов {nf}, треугольников {ntri}")
    print(f"длина кольца трассы: {ts.length():.1f} м сцены")


if __name__ == "__main__":
    main()
