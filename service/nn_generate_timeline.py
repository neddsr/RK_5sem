# -*- coding: utf-8 -*-
"""
ШАГ 2 (данные от нейросети): временная сетка с отсчётами для анимации.

По заданию (п.3) для каждого временного отсчёта нейросеть определяет:
  * координаты центра фигуры (машины);
  * её ориентацию по трём углам (рыскание yaw, тангаж pitch, крен roll);
  * координаты ПОДВИЖНОГО точечного источника света;
  * координаты наблюдателя и направление взгляда (тоже три угла).

Картинку по этим данным собирает исключительно наш собственный код
(render_animation.py) — нейросеть координаты во время рендера не меняет.

Соглашение об углах (одно и то же для машины и наблюдателя):
  R(yaw, pitch, roll) = Ry(yaw) * Rz(pitch) * Rx(roll),
  локальная ось +X — «вперёд» (у машины фары смотрят в +X),
  локальная ось +Y — «вверх».
  Направление взгляда наблюдателя: f = R * (1,0,0).

Наблюдатель ОБЛЕТАЕТ машину по круговой орбите: его позиция — центр машины
плюс радиус-вектор, вращающийся в горизонтальной плоскости, а направление
взгляда всегда точно на центр машины (три угла yaw/pitch/roll из вектора f).
Камера вращается МЕДЛЕННЕЕ, чем машина проходит повороты (1 оборот камеры
против 2 оборотов машины за анимацию), поэтому ракурс постоянно меняется:
за анимацию направление обзора обходит машину на полный оборот.

Движения согласованы так, чтобы GIF зацикливался бесшовно:
  * машина проезжает ровно ДВА круга по трассе (s = 2*L*i/N);
  * наблюдатель делает ровно один оборот вокруг машины (вдвое медленнее);
  * источник света делает ровно один оборот по своей орбите — в отсчёте N
    его координаты совпадают с отсчётом 0, поэтому стык освещённости
    бесшовный.

Источник света подвижный: точечный источник облетает трассу по окружности
радиуса LIGHT_R на высоте LIGHT_H вокруг центра трассы. Пока машина ходит
по кольцу, источник независимо кружит над сценой: расстояние r от источника
до машины меняется от ~176 до ~389, и «пятно света» заметно плывёт по трассе.

Запуск:  python service/nn_generate_timeline.py
Результат: service/timeline.json
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import track_spline as ts

FRAMES = 180
FPS = 15
LAPS = 2                   # машина делает ровно 2 круга за анимацию
LIGHT_ORBITS = 1           # источник делает ровно 1 оборот за анимацию
LIGHT_R = 150.0            # радиус орбиты источника света вокруг центра трассы
LIGHT_H = 175.0            # высота источника света над землёй
LIGHT_START_DEG = -95.0    # стартовое положение источника (над стартовой прямой)
TRACK_CENTER = (13.0, -18.0)   # центр трассы (центроид опорных точек сплайна)
I0 = 90000.0               # I ~ 2.9 под источником, ~0.6 на дальней стороне трассы
N_EXP = 1                  # показатель степени в I = I0 * cos^n(a) / r^2

ORBIT_R = 6.4              # радиус орбиты наблюдателя вокруг машины
ORBIT_H = 2.0              # высота наблюдателя над центром машины
LOOK_UP = 0.55             # точка взгляда — центр кузова (чуть выше полотна)
ORBIT_START_DEG = 25.0     # стартовое положение наблюдателя на орбите
MAX_LEAN_DEG = 2.5         # крен машины в поворотах
Y_ROAD = 0.05              # уровень полотна дороги (совпадает с ландшафтом)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def orbit_camera(car_pos, phase):
    """Положение и углы наблюдателя для орбитальной камеры.

    Наблюдатель кружит вокруг машины: за анимацию — ровно один полный
    оборот (целое число оборотов => GIF зацикливается бесшовно).
    Направление взгляда — всегда точно в центр кузова машины."""
    th = math.radians(ORBIT_START_DEG) + 2.0 * math.pi * phase
    cam_pos = car_pos + np.array([ORBIT_R * math.cos(th), ORBIT_H,
                                  ORBIT_R * math.sin(th)])
    look_at = car_pos + np.array([0.0, LOOK_UP, 0.0])
    f = look_at - cam_pos
    f = f / np.linalg.norm(f)
    yaw = math.atan2(-f[2], f[0])
    pitch = math.asin(max(-1.0, min(1.0, f[1])))
    return cam_pos, (yaw, pitch, 0.0)


def light_position(phase):
    """Координаты подвижного точечного источника света.

    Источник облетает трассу по горизонтальной окружности радиуса LIGHT_R
    на высоте LIGHT_H вокруг центра трассы. За анимацию он делает ровно
    LIGHT_ORBITS полных оборота (целое число => бесшовный стык GIF):
    th = LIGHT_START_DEG + 360 * LIGHT_ORBITS * phase, phase = i / FRAMES."""
    th = math.radians(LIGHT_START_DEG) + 2.0 * math.pi * LIGHT_ORBITS * phase
    return np.array([TRACK_CENTER[0] + LIGHT_R * math.cos(th),
                     LIGHT_H,
                     TRACK_CENTER[1] + LIGHT_R * math.sin(th)])


def main():
    L = ts.length()
    samples = []
    for i in range(FRAMES):
        t = i / FPS
        s = LAPS * L * i / FRAMES                 # ровно два круга за анимацию
        car_pos = ts.pos_at(s)
        car_pos = car_pos + np.array([0.0, Y_ROAD, 0.0])   # центр стоит на полотне дороги
        yaw = ts.yaw_at(s)
        # крен: машина слегка заваливается наружу поворота (уже в градусах)
        curv = ts.curvature_at(s)
        roll = MAX_LEAN_DEG * math.tanh(curv * 120.0) / math.tanh(1.0)
        # источник света подвижный: облетает трассу по своей орбите;
        # освещённость по I = I0 * cos^n(a) / r^2 меняется и от движения
        # машины по трассе, и от полёта самого источника
        light_pos = light_position(i / FRAMES)
        obs_pos, (oyaw, opitch, oroll) = orbit_camera(car_pos, i / FRAMES)

        r4 = lambda v: [round(float(x), 4) for x in v]
        samples.append({
            "i": i,
            "t": round(t, 4),
            "car": {
                "center": r4(car_pos),
                "angles_deg": r4([math.degrees(yaw), 0.0, roll]),
            },
            "light": {
                "position": r4(light_pos),
            },
            "observer": {
                "position": r4(obs_pos),
                "angles_deg": r4([math.degrees(oyaw), math.degrees(opitch), math.degrees(oroll)]),
            },
        })

    timeline = {
        "meta": {
            "description": "Временная сетка отсчётов, сгенерированная нейросетью по п.3 задания",
            "model": "BMW M3 GTR (data/car.obj)",
            "scene": "кольцевая гоночная трасса (data/landscape.obj)",
            "frames": FRAMES,
            "fps": FPS,
            "duration_s": round(FRAMES / FPS, 3),
            "illumination_formula": "I = I0 * cos^n(alpha) / r^2",
            "I0": I0,
            "n": N_EXP,
            "light_mode": "подвижный точечный источник: облёт трассы по окружности",
            "light_motion": {
                "center": [TRACK_CENTER[0], 0.0, TRACK_CENTER[1]],
                "radius": LIGHT_R,
                "height": LIGHT_H,
                "start_deg": LIGHT_START_DEG,
                "orbits_per_loop": LIGHT_ORBITS,
            },
            "camera_mode": "орбитальная, медленная: 1 оборот камеры против 2 кругов машины за анимацию",
            "angles_convention": "R = Ry(yaw)*Rz(pitch)*Rx(roll); локальная +X — вперёд, +Y — вверх",
            "units": "условные метры (длина машины 4.2)",
        },
        "samples": samples,
    }
    # сетка лежит рядом со скриптом НС (service/timeline.json)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timeline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(timeline, f, ensure_ascii=False, indent=1)
    lp = light_position(0.0)
    print(f"timeline.json: {FRAMES} отсчётов, длина круга {L:.1f}, "
          f"скорость {LAPS * L / (FRAMES / FPS):.1f} м/с сцены")
    print(f"источник света подвижный: старт ({lp[0]:.1f}, {lp[1]:.1f}, {lp[2]:.1f}), "
          f"орбита R={LIGHT_R:.0f} на высоте {LIGHT_H:.0f}, "
          f"{LIGHT_ORBITS} оборот за анимацию")


if __name__ == "__main__":
    main()
