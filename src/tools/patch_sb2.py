# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()

pairs = [
    ('  scrollbar-width:thin; scrollbar-color:var(--sb) transparent}',
     '  scrollbar-width:thin; scrollbar-color:rgba(255,255,255,.16) transparent}\n'
     'html[data-theme="light"] .scrollbody{scrollbar-color:rgba(17,24,39,.22) transparent}'),
    ('.scrollbody::-webkit-scrollbar-thumb{background:var(--sb); border-radius:4px}',
     '.scrollbody::-webkit-scrollbar-thumb{background:rgba(255,255,255,.16); border-radius:4px}\n'
     'html[data-theme="light"] .scrollbody::-webkit-scrollbar-thumb{background:rgba(17,24,39,.22)}'),
]

log = []
for i, (o, w) in enumerate(pairs):
    c = s.count(o)
    log.append('pair%d hit=%d' % (i, c))
    if c:
        s = s.replace(o, w, 1)

io.open(p, 'w', encoding='utf-8').write(s)
log.append('bytes=%d' % len(s))
io.open(r'F:\mingyan\tmp\patch5.log', 'w', encoding='utf-8').write('\n'.join(log))