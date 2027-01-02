# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()

pairs = [
    ('scrollbar-color:rgba(255,255,255,.16) transparent}',
     'scrollbar-color:rgba(255,255,255,.10) transparent;\n'
     '  -webkit-mask-image:linear-gradient(180deg,#000 calc(100% - 18px),transparent);\n'
     '  mask-image:linear-gradient(180deg,#000 calc(100% - 18px),transparent)}'),
    ('.scrollbody::-webkit-scrollbar-thumb{background:rgba(255,255,255,.16); border-radius:4px}',
     '.scrollbody::-webkit-scrollbar-thumb{background:rgba(255,255,255,.10); border-radius:4px}'),
    ('html[data-theme="light"] .scrollbody{scrollbar-color:rgba(17,24,39,.22) transparent}',
     'html[data-theme="light"] .scrollbody{scrollbar-color:rgba(17,24,39,.18) transparent}'),
]

log = []
for i, (o, w) in enumerate(pairs):
    c = s.count(o)
    log.append('pair%d hit=%d' % (i, c))
    if c:
        s = s.replace(o, w, 1)

io.open(p, 'w', encoding='utf-8').write(s)
log.append('bytes=%d' % len(s))
io.open(r'F:\mingyan\tmp\patch6.log', 'w', encoding='utf-8').write('\n'.join(log))