# -*- coding: utf-8 -*-
"""
ШАГ 4 (наш код): сборка готовых кадров в GIF-файл (п.5 задания).

Кадры из output/frames складываются в анимацию output/bmw_animation.gif
(15 кадров/с, бесконечный цикл). Три показательных кадра копируются в
output/samples/ для вставки в README.

Запуск:  python src/make_gif.py
"""
import os
import shutil

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FRAMES_DIR = os.path.join(ROOT, "output", "frames")
GIF_PATH = os.path.join(ROOT, "output", "bmw_animation.gif")
SAMPLES_DIR = os.path.join(ROOT, "output", "samples")
FPS = 15


def main():
    names = sorted(f for f in os.listdir(FRAMES_DIR) if f.endswith(".png"))
    if not names:
        raise SystemExit("Нет кадров в output/frames — сначала запустите render_animation.py")
    print(f"кадров: {len(names)}")
    imgs = []
    for name in names:
        img = Image.open(os.path.join(FRAMES_DIR, name)).convert("RGB")
        imgs.append(img.quantize(colors=256, method=Image.MEDIANCUT,
                                 dither=Image.Dither.NONE))
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    for idx in (0, len(imgs) // 2, len(imgs) - 1):
        imgs[idx].convert("RGB").save(os.path.join(SAMPLES_DIR, f"sample_{idx:03d}.png"))
    imgs[0].save(GIF_PATH, save_all=True, append_images=imgs[1:],
                 # задержка кадра в GIF хранится с шагом 10 мс: 1000/15 = 66.7 мс
                 # округляется до 70 мс (реальное воспроизведение ~14.3 fps)
                 duration=70, loop=0, optimize=True)
    size_mb = os.path.getsize(GIF_PATH) / 1e6
    print(f"GIF: {GIF_PATH} ({size_mb:.1f} МБ, {len(imgs)} кадров, {FPS} fps)")


if __name__ == "__main__":
    main()
