# -*- coding: utf-8 -*-
"""
ШАГ 3 (наш код): рендер анимации по данным нейросети.

Читает data/car.obj, data/landscape.obj и service/timeline.json и для каждого
временного отсчёта:
  * ставит машину в центр и ориентацию из отсчёта (матрица Ry*Rz*Rx);
  * строит лучи из позиции наблюдателя по трём его углам;
  * находит ближайшие пересечения (две сетки + DDA + Мёллер-Трумбор);
  * красит грани по формуле I = I0 * cos^n(alpha) / r^2 с параметрами I0, n
    и координатами источника света из того же отсчёта;
  * сохраняет готовый кадр в PNG.
Никакая нейросеть на этапе рендера не используется — только наши алгоритмы.

Запуск:
  python src/render_animation.py                 # все кадры из timeline.json, 640x480
  python src/render_animation.py --limit 2       # первые 2 кадра (быстрый тест)
  python src/render_animation.py --res 320x240   # другое разрешение
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from obj_loader import load_obj
from materials import CAR_COLORS, LANDSCAPE_COLORS, build_palette
from raytracer import model_matrix, pixel_rays, prepare_grid, render_frame

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

CAR_TARGET_LENGTH = 4.2      # длина машины в единицах сцены («метрах»)
LAND_CELL = 11.0             # размер ячейки сетки ландшафта
CAR_CELL = 0.24              # размер ячейки мелкой сетки машины
SKY_RGB = (143, 199, 235)    # цвет фона-неба, как в примере
FOV_DEG = 55.0


def load_car_normalized(path):
    """Модель машины: масштаб до 4.2 по длине (ось X), центр в (0,0,0),
    колёса касаются плоскости y=0. Локальная ось +X — «вперёд» (там фары)."""
    car = load_obj(path)
    bb_min, bb_max = car.bbox()
    scale = CAR_TARGET_LENGTH / float(bb_max[0] - bb_min[0])
    cx = 0.5 * (bb_min[0] + bb_max[0])
    cz = 0.5 * (bb_min[2] + bb_max[2])
    v = car.verts.copy()
    v[:, 0] = (v[:, 0] - cx) * scale
    v[:, 2] = (v[:, 2] - cz) * scale
    v[:, 1] = (v[:, 1] - bb_min[1]) * scale
    car.verts = v.astype(np.float32)
    return car


def face_normals(tris):
    """Нормали граней (по обходу вершин), нормированные; вырожденные -> +Y."""
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    nz = ln > 1e-12
    n[nz] = n[nz] / ln[nz, None]
    n[~nz] = (0.0, 1.0, 0.0)
    return np.ascontiguousarray(n, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="Лучевой рендер анимации по timeline.json")
    ap.add_argument("--res", default="640x480", help="размер кадра ШИРхВЫС")
    ap.add_argument("--limit", type=int, default=0, help="рендерить только первые N кадров")
    ap.add_argument("--only", default="", help="рендерить только перечисленные кадры, напр. 0,22,45")
    ap.add_argument("--fov", type=float, default=FOV_DEG)
    args = ap.parse_args()

    width, height = (int(x) for x in args.res.lower().split("x"))

    car = load_car_normalized(os.path.join(ROOT, "data", "car.obj"))
    land = load_obj(os.path.join(ROOT, "data", "landscape.obj"))
    # временная сетка лежит в service/ (всё, кроме рендера и сборки GIF,
    # вынесено в отдельную папку service/)
    timeline = json.load(open(os.path.join(ROOT, "service", "timeline.json"),
                              encoding="utf-8"))
    meta = timeline["meta"]

    # единая палитра: сначала материалы машины, затем ландшафта
    mat_names = list(car.mat_names) + [m for m in land.mat_names if m not in car.mat_names]
    remap = {name: i for i, name in enumerate(mat_names)}
    palette = build_palette(mat_names, CAR_COLORS, LANDSCAPE_COLORS)
    car_mats = np.asarray([remap[n] for n in car.mat_names], dtype=np.int32)[car.mat_ids]
    land_mats = np.asarray([remap[n] for n in land.mat_names], dtype=np.int32)[land.mat_ids]

    # --- статичная часть сцены: сетка ландшафта строится один раз ---
    land_tris = np.ascontiguousarray(land.verts[land.tris], dtype=np.float32)
    land_normals = face_normals(land_tris)
    grid_l = prepare_grid(land_tris, LAND_CELL, max_cells_axis=160)

    print(f"сцена: ландшафт {land_tris.shape[0]} трис (сетка {len(grid_l['starts']) - 1} ячеек), "
          f"машина {car.n_faces} трис, материалов {len(mat_names)}, кадров {len(timeline['samples'])}")

    out_dir = os.path.join(ROOT, "output", "frames")
    os.makedirs(out_dir, exist_ok=True)

    samples = timeline["samples"]
    if args.limit:
        samples = samples[:args.limit]
    if args.only:
        want = {int(x) for x in args.only.split(",") if x.strip()}
        samples = [s for s in samples if s["i"] in want]

    I0 = float(meta["I0"])
    n_exp = float(meta["n"])
    total_t0 = time.time()
    for s in samples:
        t0 = time.time()
        # --- машина: перенос в точку отсчёта и ориентация ---
        yaw, pitch, roll = (np.radians(a) for a in s["car"]["angles_deg"])
        center = np.asarray(s["car"]["center"], dtype=np.float64)
        R = model_matrix(yaw, pitch, roll)
        world = np.ascontiguousarray(car.verts @ R.T + center, dtype=np.float32)
        car_tris = np.ascontiguousarray(world[car.tris], dtype=np.float32)
        car_normals = face_normals(car_tris)
        grid_c = prepare_grid(car_tris, CAR_CELL, max_cells_axis=48)

        # --- первичные лучи из позиции наблюдателя ---
        ox, oy, oz = s["observer"]["position"]
        oyaw, opitch, oroll = (np.radians(a) for a in s["observer"]["angles_deg"])
        dirs = pixel_rays((ox, oy, oz), oyaw, opitch, oroll, width, height, args.fov)

        lx, ly, lz = s["light"]["position"]
        rgb = render_frame(ox, oy, oz, dirs,
                           grid_l["tris"], grid_l["ee"], land_normals, land_mats,
                           grid_l["starts"], grid_l["tri_idx"],
                           grid_l["origin"], grid_l["cell"], grid_l["dims"], grid_l["bounds"],
                           grid_c["tris"], grid_c["ee"], car_normals, car_mats,
                           grid_c["starts"], grid_c["tri_idx"],
                           grid_c["origin"], grid_c["cell"], grid_c["dims"], grid_c["bounds"],
                           palette, lx, ly, lz, I0, n_exp, *SKY_RGB)
        img = rgb.reshape(height, width, 3)
        Image.fromarray(img).save(os.path.join(out_dir, f"frame_{s['i']:03d}.png"))
        print(f"кадр {s['i']:3d}: {time.time() - t0:5.2f} c "
              f"(трис в сетке машины: {grid_c['starts'][-1]})", flush=True)
    print(f"готово за {time.time() - total_t0:.1f} c -> {out_dir}")


if __name__ == "__main__":
    main()
