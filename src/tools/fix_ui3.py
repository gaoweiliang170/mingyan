# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
s = open(p, encoding='utf-8').read()

old = 'if (!)) continue;'
new = 'if (!line.st)) continue;'
print('has_old', old in s)
s = s.replace(old, new)

open(p, 'w', encoding='utf-8').write(s)

s2 = open(p, encoding='utf-8').read()
print('has_old_after', old in s2)
print('has_new', new in s2)

i = s2.find(new)
print('---- context ----')
print(s2[max(0, i - 900):i + 700])