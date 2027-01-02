# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
lines = open(p, encoding='utf-8').read().split('\n')

NEW_TRY = "try { ev = JSON.parses*/, '')); } catch(e){ continue; }"

done = False
for i, ln in enumerate(lines):
    if ln.strip() == 'let ev;':
        prev = lines[i - 1]
        ind1 = prev[:len(prev) - len(prev.lstrip())]
        lines[i - 1] = ind1 + '// SSE 行前缀在 JSON.parse 前统一剥离'
        nxt = lines[i + 1]
        ind2 = nxt[:len(nxt) - len(nxt.lstrip())]
        lines[i + 1] = ind2 + NEW_TRY
        print('fixed line', i, '->', lines[i - 1].strip(), '|', lines[i + 1].strip())
        done = True
        break

print('found_block', done)
open(p, 'w', encoding='utf-8').write('\n'.join(lines))

s2 = open(p, encoding='utf-8').read()
print('has_new_try', NEW_TRY in s2)
i2 = s2.find('let ev;')
print('---- context ----')
print(s2[max(0, i2 - 300):i2 + 320])