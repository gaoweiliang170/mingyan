# -*- coding: utf-8 -*-
"""对运行中的后端做一次端到端对话测试（含工具调用）"""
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
    'max_tokens': 128,
}).encode('utf-8')

req = urllib.request.Request(BASE + '/api/chat', data=body,
                             headers={'Content-Type': 'application/json'})
t0 = time.time()
text = ''
events = []
with urllib.request.urlopen(req, timeout=600) as r:
    buf = b''
    while True:
        chunk = r.read(1)
        if not chunk:
            break
        buf += chunk
        if buf.endswith(b'\n\n'):
            line = buf.decode('utf-8', 'replace').strip()
            buf = b''
            if not):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            events.append(ev)
            if ev.get('type') == 'delta':
                text += ev.get('text', '')
            elif ev.get('type') == 'think':
                events.append({'type': 'think_seen'})
            elif ev.get('type') in ('tool_call', 'tool_result', 'error', 'stopped'):
                print('[event]', json.dumps(ev, ensure_ascii=False)[:300])
            elif ev.get('type') == 'final':
                break

print('---- answer ----')
print(text.strip()[:1200])
print('---- stats ----')
print('seconds=%.1f chars=%d events=%d' % (time.time() - t0, len(text), len(events)))