# -*- coding: utf-8 -*-
"""对运行中的后端做一次端到端对话测试"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:50726'
MSG = sys.argv[2] if len(sys.argv) > 2 else '你是谁？请用一句话介绍自己。'

body = json.dumps({
    'message': MSG,
    'history': [],
    'tools_enabled': True,
    'auto_allow': [],
    'deep_think': False,
    'temp': 0.0,
    'max_tokens': 96,
}).encode('utf-8')

req = urllib.request.Request(BASE + '/api/chat', data=body,
                             headers={'Content-Type': 'application/json'})
D = chr(100)  # 'd'
t0 = time.time()
text = ''
n_ev = 0
kinds = []
with urllib.request.urlopen(req, timeout=900) as r:
    buf = b''
    while True:
        chunk = r.read(1)
        if not chunk:
            break
        buf += chunk
        if buf.endswith(b'\n\n'):
            line = buf.decode('utf-8', 'replace').strip()
            buf = b''
            if not line or line[0] != D:
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            n_ev += 1
            t = ev.get('type')
            if t == 'delta':
                text += ev.get('text', '')
            elif t == 'think':
                if 'think' not in kinds:
                    kinds.append('think')
            elif t in ('tool_call', 'tool_result', 'error', 'stopped'):
                kinds.append(t)
                print('[event]', json.dumps(ev, ensure_ascii=False)[:280], flush=True)
            elif t == 'final':
                kinds.append('final')
                break

print('---- answer ----')
print(text.strip()[:1200])
print('---- stats ----')
print('seconds=%.1f chars=%d events=%d kinds=%s' % (
    time.time() - t0, len(text), n_ev, ','.join(kinds)))