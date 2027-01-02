# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
lines = open(p, encoding='utf-8').read().split('\n')

out = []
dropped = []
for ln in lines:
    st = ln.strip()
    if st.startswith('if (!') and 'continue' in st and 'startsWith' not in st and 'JSON' not in st:
        dropped.append(st)
        continue
    if st.startswith('// SSE'):
        dropped.append(st)
        continue
    out.append(ln)

print('dropped_lines', len(dropped))
for d in dropped:
    print('  -', d[:100])

open(p, 'w', encoding='utf-8').write('\n'.join(out))

s2 = open(p, encoding='utf-8').read()
i = s2.find('let ev;')
print('---- context ----')
print(s2[max(0, i - 420):i + 340])