# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
lines = open(p, encoding='utf-8').read().split('\n')

# 先定位 SSE 解析片段
start = None
for i, ln in enumerate(lines):
    if 'let ev' in ln:
        start = i
        break
print('---- BEFORE ----')
if start is not None:
    for j in range(max(0, start - 8), min(len(lines), start + 8)):
        print('%4d| %s' % (j + 1, lines[j]))
else:
    print('let ev not found')

# 用正则字面量写法，避免任何引号嵌套
target = "if (!//.test(line)) continue;"
cnt = 0
for i, ln in enumerate(lines):
    st = ln.strip()
    if st.startswith('if (!') and 'continue' in st and 'startsWith' not in st and 'test(line)' not in st:
        indent = ln[:len(ln) - len(ln.lstrip())]
        lines[i] = indent + target
        cnt += 1
        print('replaced line %d: %s  ->  %s' % (i + 1, st[:80], target))

open(p, 'w', encoding='utf-8').write('\n'.join(lines))
print('---- AFTER ----')
lines2 = open(p, encoding='utf-8').read().split('\n')
s2 = '\n'.join(lines2)
i2 = s2.find(target)
if i2 >= 0:
    ln_no = s2[:i2].count('\n') + 1
    for j in range(max(0, ln_no - 8), min(len(lines2), ln_no + 8)):
        print('%4d| %s' % (j + 1, lines2[j]))
print('replaced_count', cnt)