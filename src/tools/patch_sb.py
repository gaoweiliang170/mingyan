# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()

pairs = [
    ('--bar:rgba(10,11,15,.5); --fade:rgba(8,9,12,.9);',
     '--bar:rgba(10,11,15,.5); --fade:rgba(8,9,12,.9); --sb:rgba(255,255,255,.16);'),
    ('--bar:rgba(255,255,255,.74); --fade:rgba(245,246,250,.93);',
     '--bar:rgba(255,255,255,.74); --fade:rgba(245,246,250,.93); --sb:rgba(17,24,39,.20);'),
    ('.scrollbody{flex:1 1 auto; min-height:0; overflow-y:auto; display:flex;\n'
     '  flex-direction:column; gap:14px; padding-right:3px; scrollbar-width:thin}',
     '.scrollbody{flex:1 1 auto; min-height:0; overflow-y:auto; display:flex;\n'
     '  flex-direction:column; gap:14px; padding-right:5px;\n'
     '  scrollbar-width:thin; scrollbar-color:var(--sb) transparent}'),
    ('.scrollbody::-webkit-scrollbar-thumb{background:var(--line2); border-radius:4px}',
     '.scrollbody::-webkit-scrollbar-thumb{background:var(--sb); border-radius:4px}'),
]

log = []
for i, (o, w) in enumerate(pairs):
    c = s.count(o)
    log.append('pair%d hit=%d' % (i, c))
    if c:
        s = s.replace(o, w, 1)

io.open(p, 'w', encoding='utf-8').write(s)
log.append('bytes=%d' % len(s))
io.open(r'F:\mingyan\tmp\patch4.log', 'w', encoding='utf-8').write('\n'.join(log))