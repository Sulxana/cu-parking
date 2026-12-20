"""Printable map of the yard for the toy-car demo.

Makes three PDFs in docs/print/ (needs Microsoft Edge for printing):
  - map_poster_1-64.pdf   one long sheet at 1:64 (toy-car scale), for a print shop
  - map_tiles_A4_1-64.pdf the same map on A4 pages to tape together (10 mm overlap)
  - map_overview_A3.pdf   the whole yard on one A3 page
Run:  .venv/Scripts/python backend/print_map.py
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from spots import build_spots  # noqa: E402

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "print"))
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
X0, Z0, X1, Z1 = -25, -15, 195, 945          # printed area in decimetres
SCALE_MM_PER_DM = 100 / 64                     # 1:64 -> 1 dm = 1.5625 mm


def svg(width_mm, height_mm):
    R = lambda x, y, w, h, f, ex="": f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" {ex}/>'
    h = R(X0, Z0, X1 - X0, Z1 - Z0, "#ffffff")
    h += R(X0, Z0, 25, Z1 - Z0, "#e4e4e4") + R(X0, Z0, 192, 15, "#e4e4e4") + R(X0, 937, X1 - X0, 8, "#e4e4e4")
    h += R(3, 90, 53, 284, "#f2f2f2", 'stroke="#999" stroke-width="1"')                # raised pad
    h += R(0, 374, 57, 139, "#dcdcdc") + R(129, 613, 38, 186, "#dcdcdc")               # annex, technical building
    h += R(148, 330, 17, 25, "#dcdcdc") + R(148, 359, 17, 25, "#dcdcdc")               # booths
    h += R(147, 802, 20, 135, "none", 'stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"')
    h += '<line x1="147" y1="0" x2="147" y2="328" stroke="#c33" stroke-width="2.5"/>'
    h += '<line x1="167" y1="470" x2="167" y2="600" stroke="#c33" stroke-width="3"/>'
    h += '<line x1="167" y1="390" x2="167" y2="464" stroke="#0a5" stroke-width="4" stroke-dasharray="8 5"/>'
    t = lambda x, y, s, ex="": f'<text x="{x}" y="{y}" font-family="Noto Sans Georgian, Arial" {ex}>{s}</text>'
    h += t(-12, 470, "შენობა", 'font-size="12" fill="#666" text-anchor="middle" transform="rotate(-90 -12 470)"')
    h += t(28, 444, "მიშენება", 'font-size="10" fill="#555" text-anchor="middle" transform="rotate(-90 28 444)"')
    h += t(148, 706, "ტექ. ნაგებობა", 'font-size="9" fill="#555" text-anchor="middle" transform="rotate(-90 148 706)"')
    h += t(180, 427, "ჭიშკარი", 'font-size="10" fill="#0a5" font-weight="700" text-anchor="middle" transform="rotate(-90 180 427)"')
    h += t(180, 160, "ახვინძის შესახვევი", 'font-size="9" fill="#777" text-anchor="middle" transform="rotate(-90 180 160)"')
    h += t(185, -3, "↑ ჩ", 'font-size="10" fill="#333" text-anchor="middle"')
    for s in build_spots():
        pts = " ".join(f"{x},{y}" for x, y in s["pts"])
        cx = sum(p[0] for p in s["pts"]) / len(s["pts"])
        cy = sum(p[1] for p in s["pts"]) / len(s["pts"])
        fill = "#dbe6ff" if s["type"] == "disabled" else "#fff6d6" if s["type"] == "vip" else "none"
        h += f'<polygon points="{pts}" fill="{fill}" stroke="#d4a000" stroke-width="1.6" stroke-linejoin="round"/>'
        h += t(cx, cy + 3.5, s["id"], 'font-size="10" font-weight="700" fill="#333" text-anchor="middle"')
    # scale bar: 5 m
    h += R(5, 925, 50, 2.5, "#333") + t(30, 921, "5 მ", 'font-size="8" fill="#333" text-anchor="middle"')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" '
            f'viewBox="{X0} {Z0} {X1 - X0} {Z1 - Z0}">{h}</svg>')


def page(body, size, extra_css=""):
    return (f'<!DOCTYPE html><html lang="ka"><head><meta charset="utf-8">'
            f'<link rel="stylesheet" href="../../static/fonts/fonts.css">'
            f'<style>@page{{size:{size};margin:0}}body{{margin:0}}{extra_css}</style></head><body>{body}</body></html>')


def to_pdf(html_path, pdf_path):
    import tempfile
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    profile = tempfile.mkdtemp(prefix="edge-print-")     # separate profile: do not hand off to a running Edge
    r = subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                    f"--user-data-dir={profile}", f"--print-to-pdf={os.path.abspath(pdf_path)}",
                    "file:///" + os.path.abspath(html_path).replace("\\", "/")],
                   capture_output=True, timeout=180)
    import time
    for _ in range(40):                 # Edge may finish writing a moment after it exits
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0:
            break
        time.sleep(0.5)
    if not os.path.exists(pdf_path):
        raise SystemExit(f"PDF was not created: {pdf_path}\n{r.stderr.decode(errors='ignore')[-600:]}")


def main():
    os.makedirs(OUT, exist_ok=True)
    w, h = (X1 - X0) * SCALE_MM_PER_DM, (Z1 - Z0) * SCALE_MM_PER_DM          # ~344 x 1500 mm
    files = {}
    # 1) poster at 1:64
    files["map_poster_1-64"] = page(svg(w, h), f"{w + 20:.0f}mm {h + 20:.0f}mm", "svg{margin:10mm;display:block}")
    # 2) A4 tiles at 1:64 with overlap
    tw, th, ov = 190, 277, 10
    cols = int((w - ov) // (tw - ov)) + 1
    rows = int((h - ov) // (th - ov)) + 1
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x, y = c * (tw - ov), r * (th - ov)
            tiles.append(f'<div class="pg"><div class="win" style="width:{tw}mm;height:{th}mm">'
                         f'<div style="position:absolute;left:{-x}mm;top:{-y}mm">{svg(w, h)}</div></div>'
                         f'<p>რიგი {r + 1}/{rows} · სვეტი {c + 1}/{cols} · მასშტაბი 1:64 · გადაფარვა 10 მმ</p></div>')
    files["map_tiles_A4_1-64"] = page("".join(tiles), "A4",
                                      ".pg{width:210mm;height:297mm;page-break-after:always;position:relative}"
                                      ".win{position:absolute;left:10mm;top:8mm;overflow:hidden;outline:0.3mm dashed #aaa}"
                                      "p{position:absolute;left:10mm;bottom:4mm;margin:0;font:9pt 'Noto Sans Georgian',Arial;color:#666}")
    # 3) overview on A3
    k = min(277 / w, 365 / h)
    files["map_overview_A3"] = page(f'<h1>CU Parking · ეზოს რუკა</h1>{svg(w * k, h * k)}', "A3",
                                    "body{padding:10mm;font-family:'Noto Sans Georgian',Arial}h1{font-size:16pt;margin:0 0 4mm}")
    for name, html in files.items():
        hp = os.path.join(OUT, name + ".html")
        open(hp, "w", encoding="utf-8").write(html)
        to_pdf(hp, os.path.join(OUT, name + ".pdf"))
        print("wrote", name + ".pdf")
        os.remove(hp)
    print(f"1:64 map is {w:.0f} x {h:.0f} mm; A4 tiles: {rows} rows x {cols} columns")


if __name__ == "__main__":
    main()
