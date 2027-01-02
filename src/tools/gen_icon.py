# -*- coding: utf-8 -*-
"""生成铭言桌面应用图标（渐变圆角方块 + 铭字）"""
import os
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = r'F:\mingyan\desktop\assets'
os.makedirs(OUT_DIR, exist_ok=True)

SIZE = 512
img = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# 渐变底：蓝 -> 紫
grad = Image.new('RGB', (SIZE, SIZE))
gp = grad.load()
c1 = (76, 141, 255)
c2 = (138, 92, 255)
for y in range(SIZE):
    for x in range(0, SIZE, 4):
        t = (x / SIZE * 0.45 + y / SIZE * 0.55)
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        for dx in range(4):
            if x + dx < SIZE:
                gp[x + dx, y] = (r, g, b)

# 圆角蒙版
mask = Image.new('L', (SIZE, SIZE), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, SIZE - 1, SIZE - 1], radius=118, fill=255)
img.paste(grad, (0, 0), mask)

# 顶部高光
hl = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
ImageDraw.Draw(hl).ellipse([-SIZE * 0.25, -SIZE * 0.55, SIZE * 0.85, SIZE * 0.42], fill=(255, 255, 255, 38))
img = Image.alpha_composite(img, Image.composite(hl, Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0)), mask))

# 铭字
font = None
for fp in (r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
    if os.path.exists(fp):
        try:
            font = ImageFont.truetype(fp, 300)
            break
        except Exception:
            continue
if font:
    d = ImageDraw.Draw(img)
    txt = '铭'
    box = d.textbbox((0, 0), txt, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    x = (SIZE - w) / 2 - box[0]
    y = (SIZE - h) / 2 - box[1] - 6
    d.text((x + 3, y + 4), txt, font=font, fill=(0, 0, 0, 70))
    d.text((x, y), txt, font=font, fill=(255, 255, 255, 255))

png = os.path.join(OUT_DIR, 'mingyan.png')
ico = os.path.join(OUT_DIR, 'mingyan.ico')
img.save(png)
img.save(ico, sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
print('png', os.path.getsize(png))
print('ico', os.path.getsize(ico))
print('saved', ico)