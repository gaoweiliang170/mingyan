Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Drawing;
using System.Drawing.Imaging;

public class WinCap {
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc cb, IntPtr p);
    delegate bool EnumProc(IntPtr h, IntPtr p);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetWindowTextW(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetClassNameW(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int cmd);

    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }

    public static List<string> List(string match) {
        var res = new List<string>();
        EnumWindows((h, p) => {
            var sb = new StringBuilder(512);
            GetWindowTextW(h, sb, 512);
            var t = sb.ToString();
            if (!string.IsNullOrEmpty(t) && t.Contains(match)) {
                RECT r; GetWindowRect(h, out r);
                var cb2 = new StringBuilder(256); GetClassNameW(h, cb2, 256);
                res.Add(h.ToInt64() + "|" + t + "|" + (r.R - r.L) + "x" + (r.B - r.T) + "|" + IsWindowVisible(h) + "|" + cb2);
            }
            return true;
        }, IntPtr.Zero);
        return res;
    }

    public static int Focus(long hwnd) {
        IntPtr h = new IntPtr(hwnd);
        ShowWindow(h, 9);
        SetForegroundWindow(h);
        return 1;
    }

    public static bool Grab(long hwnd, string path) {
        IntPtr h = new IntPtr(hwnd);
        RECT r; GetWindowRect(h, out r);
        int w = r.R - r.L, hh = r.B - r.T;
        if (w <= 0 || hh <= 0) return false;
        using (var bmp = new Bitmap(w, hh)) {
            using (var g = Graphics.FromImage(bmp)) {
                IntPtr hdc = g.GetHdc();
                PrintWindow(h, hdc, 2);
                g.ReleaseHdc(hdc);
            }
            bmp.Save(path, ImageFormat.Png);
        }
        return true;
    }
}
"@

$list = [WinCap]::List([char]0x94ED + [char]0x8A00)
Write-Output "---- windows matched ----"
$list | ForEach-Object { Write-Output $_ }

if ($list.Count -gt 0) {
    $parts = $list[0].Split('|')
    $hwnd = [int64]$parts[0]
    [WinCap]::Focus($hwnd) | Out-Null
    Start-Sleep -Seconds 2
    $ok = [WinCap]::Grab($hwnd, 'F:\mingyan\shots\app_window.png')
    Write-Output ("grab=" + $ok)
    if (Test-Path 'F:\mingyan\shots\app_window.png') {
        Write-Output ("bytes=" + (Get-Item 'F:\mingyan\shots\app_window.png').Length)
    }
}