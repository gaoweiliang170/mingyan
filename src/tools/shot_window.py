# -*- coding: utf-8 -*-
"""按窗口标题抓取指定窗口画面（PrintWindow，支持被遮挡窗口）"""
import ctypes
import sys
from ctypes import wintypes as wt

from PIL import Image

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


def find_window(substr):
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def cb(h, _l):
        n = user32.GetWindowTextLengthW(h)
        if n:
            b = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, b, n + 1)
            if substr in b.value:
                found.append((h, b.value))
        return True

    user32.EnumWindows(cb, 0)
    return found


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [('biSize', wt.DWORD), ('biWidth', wt.LONG), ('biHeight', wt.LONG),
                ('biPlanes', wt.WORD), ('biBitCount', wt.WORD), ('biCompression', wt.DWORD),
                ('biSizeImage', wt.DWORD), ('biXPelsPerMeter', wt.LONG),
                ('biYPelsPerMeter', wt.LONG), ('biClrUsed', wt.DWORD),
                ('biClrImportant', wt.DWORD)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [('bmiHeader', BITMAPINFOHEADER), ('bmiColors', wt.DWORD * 3)]


def main():
    title_sub = sys.argv[1] if len(sys.argv) > 1 else 'MingYan'
    out = sys.argv[2] if len(sys.argv) > 2 else r'F:\mingyan\shots\window_shot.png'

    wins = find_window(title_sub)
    print('candidates:', [(hex(h), t) for h, t in wins])
    if not wins:
        print('NO_WINDOW')
        return 2

    # 选最大的那个窗口
    best = None
    for h, t in wins:
        r = wt.RECT()
        user32.GetWindowRect(h, ctypes.byref(r))
        area = (r.right - r.left) * (r.bottom - r.top)
        if best is None or area > best[0]:
            best = (area, h, t, r)
    _, hwnd, title, r = best
    w, h = r.right - r.left, r.bottom - r.top
    print('picked:', hex(hwnd), title, w, 'x', h)

    hdc = user32.GetWindowDC(hwnd)
    mfc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mfc, bmp)
    ok = user32.PrintWindow(hwnd, mfc, 2)
    print('PrintWindow ->', ok)

    bi = BITMAPINFO()
    bi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.bmiHeader.biWidth = w
    bi.bmiHeader.biHeight = -h
    bi.bmiHeader.biPlanes = 1
    bi.bmiHeader.biBitCount = 32
    bi.bmiHeader.biCompression = 0

    buf = ctypes.create_string_buffer(w * h * 4)
    got = gdi32.GetDIBits(mfc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    print('GetDIBits lines ->', got)

    img = Image.frombuffer('RGBA', (w, h), buf, 'raw', 'BGRA', 0, 1).convert('RGB')
    # 判断是否全黑
    small = img.resize((32, 32))
    px = list(small.getdata())
    mx = max(max(p) for p in px)
    print('max_pixel =', mx)
    img.save(out)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mfc)
    user32.ReleaseDC(hwnd, hdc)
    print('saved', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())