# -*- coding: utf-8 -*-
from PIL import Image

im = Image.open(r'F:\mingyan\shots\exe_gpu.png').convert('RGB')
pts = [(260, 200), (261, 300), (262, 400), (258, 300), (250, 300), (259, 620)]
lines = []
for x, y in pts:
    lines.append('(%d,%d) = %s' % (x, y, im.getpixel((x, y))))
# 扫描 x 255..266 在 y=300 的像素
line = ' '.join('%d:%s' % (x, im.getpixel((x, 300))) for x in range(254, 268))
lines.append(line)
im.crop((240, 160, 280, 560)).resize((80, 800)).save(r'F:\mingyan\tmp\sb_zoom.png')
open(r'F:\mingyan\tmp\px.log', 'w', encoding='utf-8').write('\n'.join(lines))