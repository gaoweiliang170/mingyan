# -*- coding: utf-8 -*-
import subprocess

r = subprocess.run(
    [r'F:\env\python311\python.exe', r'F:\mingyan\tools\shot_window.py',
     'MingYan', r'F:\mingyan\shots\exe_gpu.png'],
    capture_output=True, text=True, encoding='utf-8', errors='replace')
txt = 'RC=%s\n---OUT---\n%s\n---ERR---\n%s' % (r.returncode, r.stdout, r.stderr)
open(r'F:\mingyan\tmp\shot2.log', 'w', encoding='utf-8').write(txt)