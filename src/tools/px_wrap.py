# -*- coding: utf-8 -*-
import subprocess

r = subprocess.run([r'F:\env\python311\python.exe', r'F:\mingyan\tools\px_check.py'],
                   capture_output=True, text=True, encoding='utf-8', errors='replace')
open(r'F:\mingyan\tmp\px_rc.log', 'w', encoding='utf-8').write(
    'RC=%s\n%s\n%s' % (r.returncode, r.stdout, r.stderr))