# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
lines = open(p, encoding='utf-8').read().split('\n')

target = "if (!line.startsWith(" + chr( + chr(39) + ")) continue;"
print('target_line =', repr(target))

hits = []
for i, ln in enumerate(lines):
    st = ln.strip()
    if st.startswith('if (!') and 'continue' in st and 'startsWith' not in st:
        indent = ln[:len(ln) - len(ln.lstrip())]
        lines[i] = indent + target
        hits.append((i, ln.strip()))

print('replaced', len(hits))
for h in hits:
    print('  old:', h[1][:90])

open(p, 'w', encoding='utf-8').write('\n'.join(lines))

s2 = open(p, encoding='utf-8').read()
print('has_target', target in s2)
i = s2.find(target)
print('---- context ----')
print(s2[max(0, i - 700):i + 500])