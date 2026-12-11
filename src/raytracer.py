# -*- coding: utf-8 -*-
"""
Лучевой рендерер (п.4 задания): изображение целиком собирает наш код.

Конвейер на каждый кадр:
  1. из позиции наблюдателя через каждый пиксель проводится первичный луч;
     направление лучей строится по трём углам наблюдателя из timeline.json;
  2. сцена разбита на ДВЕ равномерные сетки ячеек-вокселей: крупная для
     статичного ландшафта (строится один раз) и мелкая по габаритному ящику
     машины (перестраивается каждый кадр — машина движется). Луч шагает по
     ячейкам алгоритмом Аманатидеса-Ву (3D-DDA), пустые ячейки пропускаются;
  3. пересечения луча с треугольниками ищутся по формуле Мёллера-Трумбора
     (рёбра треугольников предвычислены); берётся ближайшее пересечение
     из двух сеток — если луч уже нашёл попадание ближе, чем начинается
     другая сетка, та пропускается целиком;
  4. цвет ближайшей грани умножается на освещённость по формуле из задания:
         I = I0 * cos^n(alpha) / r^2,
     где alpha — угол между нормалью грани и направлением на источник света,
     r — расстояние от источника до точки пересечения; I0, n и координаты
     источника берутся из timeline.json. Лучи мимо сцены получают цвет неба.

Тяжёлые циклы написаны на numba (@njit + prange) — без внешних 3D-библиотек.
"""
import math
import numpy as np
from numba import njit, prange


# ----------------------------------------------------------------------------
# Пересечение луча с треугольником: алгоритм Мёллера-Трумбора
# ----------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _tri_hit(ox, oy, oz, dx, dy, dz,
             v0x, v0y, v0z, e1x, e1y, e1z, e2x, e2y, e2z):
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if -1e-12 < det < 1e-12:
        return -1.0
    inv = 1.0 / det
    tx = ox - v0x
    ty = oy - v0y
    tz = oz - v0z
    u = (tx * px + ty * py + tz * pz) * inv
    if u < 0.0 or u > 1.0:
        return -1.0
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if v < 0.0 or u + v > 1.0:
        return -1.0
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    if t > 1e-6:
        return t
    return -1.0


# ----------------------------------------------------------------------------
# Пересечение луча с габаритным ящиком (метод слэбов)
# ----------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _slab_hit(ox, oy, oz, dx, dy, dz, gx0, gy0, gz0, gx1, gy1, gz1):
    t0 = 0.0
    t1 = 1e30
    # ось X
    if dx > 1e-12:
        ta = (gx0 - ox) / dx
        tb = (gx1 - ox) / dx
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif dx < -1e-12:
        ta = (gx1 - ox) / dx
        tb = (gx0 - ox) / dx
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif ox < gx0 or ox > gx1:
        return False, t0, t1
    # ось Y
    if dy > 1e-12:
        ta = (gy0 - oy) / dy
        tb = (gy1 - oy) / dy
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif dy < -1e-12:
        ta = (gy1 - oy) / dy
        tb = (gy0 - oy) / dy
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif oy < gy0 or oy > gy1:
        return False, t0, t1
    # ось Z
    if dz > 1e-12:
        ta = (gz0 - oz) / dz
        tb = (gz1 - oz) / dz
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif dz < -1e-12:
        ta = (gz1 - oz) / dz
        tb = (gz0 - oz) / dz
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
    elif oz < gz0 or oz > gz1:
        return False, t0, t1
    return t0 <= t1, t0, t1


# ----------------------------------------------------------------------------
# Марш луча по сетке (Аманатидес-Ву) с поиском ближайшего треугольника
# ----------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _march_grid(ox, oy, oz, dx, dy, dz, t_enter, t_exit,
                tris, ee, starts, tri_idx, origin, cell, dims, best_t_in):
    """Возвращает (лучшее t, номер треугольника или -1)."""
    nx, ny, nz = dims[0], dims[1], dims[2]
    best_t = best_t_in
    best_m = -1
    px = ox + dx * t_enter
    py = oy + dy * t_enter
    pz = oz + dz * t_enter
    ix = int((px - origin[0]) / cell[0])
    iy = int((py - origin[1]) / cell[1])
    iz = int((pz - origin[2]) / cell[2])
    if ix < 0: ix = 0
    if iy < 0: iy = 0
    if iz < 0: iz = 0
    if ix >= nx: ix = nx - 1
    if iy >= ny: iy = ny - 1
    if iz >= nz: iz = nz - 1

    if dx > 1e-12:
        stepx = 1; tdx = cell[0] / dx; tmx = ((ix + 1) * cell[0] + origin[0] - px) / dx
    elif dx < -1e-12:
        stepx = -1; tdx = -cell[0] / dx; tmx = (ix * cell[0] + origin[0] - px) / dx
    else:
        stepx = 0; tdx = 1e30; tmx = 1e30
    if dy > 1e-12:
        stepy = 1; tdy = cell[1] / dy; tmy = ((iy + 1) * cell[1] + origin[1] - py) / dy
    elif dy < -1e-12:
        stepy = -1; tdy = -cell[1] / dy; tmy = (iy * cell[1] + origin[1] - py) / dy
    else:
        stepy = 0; tdy = 1e30; tmy = 1e30
    if dz > 1e-12:
        stepz = 1; tdz = cell[2] / dz; tmz = ((iz + 1) * cell[2] + origin[2] - pz) / dz
    elif dz < -1e-12:
        stepz = -1; tdz = -cell[2] / dz; tmz = (iz * cell[2] + origin[2] - pz) / dz
    else:
        stepz = 0; tdz = 1e30; tmz = 1e30

    for _step in range(1024):
        c = (ix * ny + iy) * nz + iz
        s0 = starts[c]
        s1 = starts[c + 1]
        for k in range(s0, s1):
            m = tri_idx[k]
            t = _tri_hit(ox, oy, oz, dx, dy, dz,
                         tris[m, 0, 0], tris[m, 0, 1], tris[m, 0, 2],
                         ee[m, 0, 0], ee[m, 0, 1], ee[m, 0, 2],
                         ee[m, 1, 0], ee[m, 1, 1], ee[m, 1, 2])
            if t > 0.0 and t < best_t:
                best_t = t
                best_m = m
        # найденное пересечение ближе границы следующей ячейки — дальше не искать
        if best_m >= 0 and best_t <= tmx and best_t <= tmy and best_t <= tmz:
            break
        if tmx <= tmy and tmx <= tmz:
            tnext = tmx
            tmx += tdx
            ix += stepx
        elif tmy <= tmz:
            tnext = tmy
            tmy += tdy
            iy += stepy
        else:
            tnext = tmz
            tmz += tdz
            iz += stepz
        if tnext > t_exit:
            break
        if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
            break
    return best_t, best_m


# ----------------------------------------------------------------------------
# Главный кернел кадра: первичные лучи по двум сеткам + освещённость
# ----------------------------------------------------------------------------
@njit(cache=True, parallel=True, fastmath=True)
def render_frame(cam_x, cam_y, cam_z, dirs,
                 tris_l, ee_l, normals_l, mats_l,
                 starts_l, tri_idx_l, origin_l, cell_l, dims_l, bound_l,
                 tris_c, ee_c, normals_c, mats_c,
                 starts_c, tri_idx_c, origin_c, cell_c, dims_c, bound_c,
                 palette, light_x, light_y, light_z, I0, n_exp,
                 sky_r, sky_g, sky_b):
    n_rays = dirs.shape[0]
    out = np.empty((n_rays, 3), np.uint8)

    for p in prange(n_rays):
        dx = dirs[p, 0]; dy = dirs[p, 1]; dz = dirs[p, 2]
        ox = cam_x; oy = cam_y; oz = cam_z
        best_t = 1e30
        best_m = -1
        best_src = -1

        # --- ландшафт ---
        ok, ta0, ta1 = _slab_hit(ox, oy, oz, dx, dy, dz, bound_l[0], bound_l[1], bound_l[2],
                                 bound_l[3], bound_l[4], bound_l[5])
        if ok:
            bt, bm = _march_grid(ox, oy, oz, dx, dy, dz, ta0, ta1,
                                 tris_l, ee_l, starts_l, tri_idx_l,
                                 origin_l, cell_l, dims_l, best_t)
            if bm >= 0:
                best_t = bt
                best_m = bm
                best_src = 0

        # --- машина: ищем только если она может быть ближе найденного ---
        ok, tb0, tb1 = _slab_hit(ox, oy, oz, dx, dy, dz, bound_c[0], bound_c[1], bound_c[2],
                                 bound_c[3], bound_c[4], bound_c[5])
        if ok and tb0 < best_t:
            bt, bm = _march_grid(ox, oy, oz, dx, dy, dz, tb0, tb1,
                                 tris_c, ee_c, starts_c, tri_idx_c,
                                 origin_c, cell_c, dims_c, best_t)
            if bm >= 0 and bt < best_t:
                best_t = bt
                best_m = bm
                best_src = 1

        # --- освещённость I = I0 * cos^n(a) / r^2 ---
        if best_m >= 0:
            hx = ox + dx * best_t
            hy = oy + dy * best_t
            hz = oz + dz * best_t
            lx = light_x - hx
            ly = light_y - hy
            lz = light_z - hz
            r2 = lx * lx + ly * ly + lz * lz
            r = math.sqrt(r2)
            if best_src == 0:
                nxx = normals_l[best_m, 0]; nyy = normals_l[best_m, 1]; nzz = normals_l[best_m, 2]
                mid = mats_l[best_m]
            else:
                nxx = normals_c[best_m, 0]; nyy = normals_c[best_m, 1]; nzz = normals_c[best_m, 2]
                mid = mats_c[best_m]
            cos_a = (nxx * lx + nyy * ly + nzz * lz) / r
            if cos_a > 0.0:
                inten = I0 * (cos_a ** n_exp) / r2
                if inten > 1.0:
                    inten = 1.0
            else:
                inten = 0.0
            # цвет = базовый цвет материала, умноженный на освещённость
            i_r = int(palette[mid, 0] * inten * 255.0 + 0.5)
            i_g = int(palette[mid, 1] * inten * 255.0 + 0.5)
            i_b = int(palette[mid, 2] * inten * 255.0 + 0.5)
            if i_r > 255: i_r = 255
            if i_g > 255: i_g = 255
            if i_b > 255: i_b = 255
            out[p, 0] = i_r; out[p, 1] = i_g; out[p, 2] = i_b
        else:
            out[p, 0] = sky_r; out[p, 1] = sky_g; out[p, 2] = sky_b

    return out


# ----------------------------------------------------------------------------
# Построение сетки: какие треугольники лежат в каждой ячейке (CSR-списки)
# ----------------------------------------------------------------------------
@njit(cache=True)
def build_grid(tris, origin, cell, dims):
    nx, ny, nz = dims[0], dims[1], dims[2]
    ncells = nx * ny * nz
    counts = np.zeros(ncells, np.int32)
    m_total = tris.shape[0]

    # проход 1: сколько треугольников попадает в каждую ячейку
    for m in range(m_total):
        ix0, ix1, iy0, iy1, iz0, iz1 = _tri_cells(tris, m, origin, cell, nx, ny, nz)
        for ix in range(ix0, ix1 + 1):
            bx = ix * ny * nz
            for iy in range(iy0, iy1 + 1):
                bxy = bx + iy * nz
                for iz in range(iz0, iz1 + 1):
                    counts[bxy + iz] += 1

    # префиксные суммы -> границы списков
    starts = np.empty(ncells + 1, np.int32)
    acc = 0
    for i in range(ncells):
        starts[i] = acc
        acc += counts[i]
    starts[ncells] = acc

    # проход 2: раскладываем номера треугольников
    tri_idx = np.empty(acc, np.int32)
    cursor = starts[:ncells].copy()
    for m in range(m_total):
        ix0, ix1, iy0, iy1, iz0, iz1 = _tri_cells(tris, m, origin, cell, nx, ny, nz)
        for ix in range(ix0, ix1 + 1):
            bx = ix * ny * nz
            for iy in range(iy0, iy1 + 1):
                bxy = bx + iy * nz
                for iz in range(iz0, iz1 + 1):
                    ci = bxy + iz
                    tri_idx[cursor[ci]] = m
                    cursor[ci] += 1
    return starts, tri_idx


@njit(cache=True)
def _tri_cells(tris, m, origin, cell, nx, ny, nz):
    minx = min(tris[m, 0, 0], tris[m, 1, 0], tris[m, 2, 0])
    maxx = max(tris[m, 0, 0], tris[m, 1, 0], tris[m, 2, 0])
    miny = min(tris[m, 0, 1], tris[m, 1, 1], tris[m, 2, 1])
    maxy = max(tris[m, 0, 1], tris[m, 1, 1], tris[m, 2, 1])
    minz = min(tris[m, 0, 2], tris[m, 1, 2], tris[m, 2, 2])
    maxz = max(tris[m, 0, 2], tris[m, 1, 2], tris[m, 2, 2])
    ix0 = int((minx - origin[0]) / cell[0]); ix1 = int((maxx - origin[0]) / cell[0])
    iy0 = int((miny - origin[1]) / cell[1]); iy1 = int((maxy - origin[1]) / cell[1])
    iz0 = int((minz - origin[2]) / cell[2]); iz1 = int((maxz - origin[2]) / cell[2])
    if ix0 < 0: ix0 = 0
    if iy0 < 0: iy0 = 0
    if iz0 < 0: iz0 = 0
    if ix1 >= nx: ix1 = nx - 1
    if iy1 >= ny: iy1 = ny - 1
    if iz1 >= nz: iz1 = nz - 1
    return ix0, ix1, iy0, iy1, iz0, iz1


# ----------------------------------------------------------------------------
# Вспомогательная математика камеры (numpy, без numba)
# ----------------------------------------------------------------------------
def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def model_matrix(yaw, pitch, roll):
    """Матрица ориентации: R = Ry(yaw) * Rz(pitch) * Rx(roll)."""
    return _rot_y(yaw) @ _rot_z(pitch) @ _rot_x(roll)


def camera_basis(yaw, pitch, roll):
    """Базис камеры по трём углам (то же соглашение, что у машины)."""
    f = _rot_y(yaw) @ _rot_z(pitch) @ np.array([1.0, 0.0, 0.0])
    up_world = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, up_world)
    n = np.linalg.norm(right)
    right = right / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    up = np.cross(right, f)
    if abs(roll) > 1e-12:
        c, s = math.cos(roll), math.sin(roll)
        right, up = right * c - up * s, up * c + right * s
    return f, right, up


def pixel_rays(cam_pos, yaw, pitch, roll, width, height, fov_deg):
    """Направления первичных лучей для всех пикселей, (H*W, 3) float32."""
    f, right, up = camera_basis(yaw, pitch, roll)
    tan_h = math.tan(math.radians(fov_deg) * 0.5)
    aspect = width / height
    xs = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0
    d = (f[None, None, :]
         + right[None, None, :] * (xs[None, :] * tan_h * aspect)[:, :, None]
         + up[None, None, :] * (ys[:, None] * tan_h)[:, :, None])
    d = d.reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.ascontiguousarray(d, dtype=np.float32)


# ----------------------------------------------------------------------------
# Подготовка сетки произвольного набора треугольников (python-обёртка)
# ----------------------------------------------------------------------------
def edges_of(tris):
    """Предвычисленные рёбра треугольников: (M, 2, 3) = [e1; e2]."""
    ee = np.stack([tris[:, 1, :] - tris[:, 0, :],
                   tris[:, 2, :] - tris[:, 0, :]], axis=1)
    return np.ascontiguousarray(ee, dtype=np.float32)


def prepare_grid(tris, cell_size, max_cells_axis=96):
    """Строит сетку по габаритам набора треугольников. Возвращает словарь
    с массивами для _march_grid. cell_size — желаемый размер ячейки."""
    lo = tris.reshape(-1, 3).min(axis=0) - 0.05
    hi = tris.reshape(-1, 3).max(axis=0) + 0.05
    dims = np.minimum(np.ceil((hi - lo) / cell_size).astype(np.int64) + 1, max_cells_axis)
    dims = np.maximum(dims, 1)
    cell = (hi - lo) / dims
    origin = lo
    starts, tri_idx = build_grid(np.ascontiguousarray(tris, dtype=np.float32),
                                 np.ascontiguousarray(origin, dtype=np.float64),
                                 np.ascontiguousarray(cell, dtype=np.float64),
                                 np.ascontiguousarray(dims, dtype=np.int64))
    bounds = np.array([origin[0], origin[1], origin[2],
                       origin[0] + cell[0] * dims[0],
                       origin[1] + cell[1] * dims[1],
                       origin[2] + cell[2] * dims[2]], dtype=np.float64)
    return {
        "tris": np.ascontiguousarray(tris, dtype=np.float32),
        "ee": edges_of(tris),
        "starts": starts, "tri_idx": tri_idx,
        "origin": np.ascontiguousarray(origin, dtype=np.float64),
        "cell": np.ascontiguousarray(cell, dtype=np.float64),
        "dims": np.ascontiguousarray(dims, dtype=np.int64),
        "bounds": bounds,
    }
