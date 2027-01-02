# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
s = open(p, encoding='utf-8').read()

old = '    S.adapters = Object.keys(r.adapters || {});'
new = '    const _a = r.adapters; S.adapters = Array.isArray(_a) ? _a.slice() : Object.keys(_a || {});'

print('has_old', old in s)
s = s.replace(old, new)
open(p, 'w', encoding='utf-8').write(s)

s2 = open(p, encoding='utf-8').read()
print('has_new', new in s2)
i = s2.find(new)
print(s2[max(0, i - 200):i + 200])