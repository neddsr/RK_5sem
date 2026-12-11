# -*- coding: utf-8 -*-
"""
Загрузчик OBJ-файлов (подмножество формата: v, f, g, usemtl).

Поддерживается:
  * вершины v x y z;
  * грани f с индексами вида i, i/j, i//k, i/j/k (индексы с 1, в том числе отрицательные);
  * полигоны с любым числом вершин (разбиваются веером на треугольники);
  * материалы usemtl (имя материала запоминается для каждой грани).
Строки vt, vn, g, s, mtllib и комментарии игнорируются: файл BMW_M3_GTR.mtl
в наборе данных отсутствует, поэтому цвета материалов задаёт materials.py.
"""
import numpy as np


class Mesh:
    """Треугольная сетка + номер материала у каждой грани."""

    def __init__(self, verts, tris, mat_names, mat_ids):
        self.verts = verts          # (N, 3) float32 — координаты вершин
        self.tris = tris            # (M, 3) int32  — индексы вершин треугольников
        self.mat_names = mat_names  # список имён материалов
        self.mat_ids = mat_ids      # (M,) int32 — номер материала каждой грани

    @property
    def n_faces(self):
        return len(self.tris)

    def bbox(self):
        v = self.verts
        return v.min(axis=0), v.max(axis=0)


def load_obj(path):
    """Читает OBJ и возвращает Mesh."""
    verts = []
    faces = []                 # (номер_материала, i0, i1, i2)
    mat_names = []
    mat_index = {}
    cur_mat = -1

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            tag = p[0]
            if tag == "v":
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif tag == "usemtl":
                name = p[1]
                if name not in mat_index:
                    mat_index[name] = len(mat_names)
                    mat_names.append(name)
                cur_mat = mat_index[name]
            elif tag == "f":
                idx = []
                for tok in p[1:]:
                    s = tok.split("/")[0]
                    i = int(s)
                    if i < 0:                       # отрицательный индекс — от конца списка
                        i = len(verts) + i + 1
                    else:                           # обычный индекс с единицы
                        i -= 1
                    idx.append(i)
                for k in range(1, len(idx) - 1):    # веерная триангуляция полигона
                    faces.append((cur_mat, idx[0], idx[k], idx[k + 1]))
            # остальные теги (vt, vn, g, s, mtllib, o, l) пропускаем

    if not verts or not faces:
        raise ValueError(f"В файле {path} нет вершин или граней")

    mesh = Mesh(
        verts=np.asarray(verts, dtype=np.float32),
        tris=np.asarray([fc[1:] for fc in faces], dtype=np.int32),
        mat_names=mat_names,
        mat_ids=np.asarray([fc[0] for fc in faces], dtype=np.int32),
    )
    return mesh
