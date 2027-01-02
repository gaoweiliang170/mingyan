Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public class WinUtil {
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc cb, IntPtr p);
    delegate bool EnumProc(IntPtr h, IntPtr p);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetWindowTextW(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetClassNameW(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] static extern bool BringWindowToTop(IntPtr h);

    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }

    public static List<string> List(string match) {
        var res = new List<string>();
        EnumWindows((h, p) => {
            var sb = new StringBuilder(512);
            GetWindowTextW(h, sb, 512);
            var t = sb.ToString();
            if (!string.IsNullOrEmpty(t) && t.Contains(match)) {
                RECT r; GetWindowRect(h, out r);
                var cn = new StringBuilder(256); GetClassNameW(h, cn, 256);
                res.Add(h.ToInt64() + "|" + t + "|" + (r.R - r.L) + "x" + (r.B - r.T) + "|" + IsWindowVisible(h) + "|" + cn + "|" + r.L + "," + r.T);
            }
            return true;
        }, IntPtr.Zero);
        return res;
    }

    public static void Focus(long hwnd) {
        IntPtr h = new IntPtr(hwnd);
        ShowWindow(h, 9);
        BringWindowToTop(h);
        SetForegroundWindow(h);
    }
}
"@

$match = [string]([char]0x94ED) + [string]([char]0x8A00)
$list = [WinUtil]::List($match)
Write-Output "---- matched windows ----"
$list | ForEach-Object { Write-Output $_ }

if ($list.Count -gt 0) {
    $parts = $list[0].Split('|')
    $hwnd = [int64]$parts[0]
    [WinUtil]::Focus($hwnd)
    Start-Sleep -Seconds 3
    Add-Type -AssemblyName System.Windows.Forms
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($b.X, $b.Y, 0, 0, $bmp.Size)
    $bmp.Save('F:\mingyan\shots\app_window.png', [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
    Write-Output ("saved bytes=" + (Get-Item 'F:\mingyan\shots\app_window.png').Length)
} else {
    Write-Output "no window found"
}