# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
lines = open(p, encoding='utf-8').read().split('\n')

bad = 'if (!//.test(line)) continue;'
# JS 模板字符串，反引号在 python 单引号字符串中无冲突
target = 'if (!line)) continue;'

cnt = 0
for i, ln in enumerate(lines):
    if bad in ln:
        indent = ln[:len(ln) - len(ln.lstrip())]
        lines[i] = indent + target
        cnt += 1

open(p, 'w', encoding='utf-8').write('\n'.join(lines))
print('replaced', cnt)

s2 = open(p, encoding='utf-8').read()
print('bad_gone', bad not in s2)
print('target_in', target in s2)
i = s2.find(target)
print(s2[max(0, i - 260):i + 260])