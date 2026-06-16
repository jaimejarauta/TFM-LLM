"""
html_to_static.py — Render the Plotly figure embedded in an exported dashboard HTML
to a static, high-quality image (vector PDF for scatter/line plots, high-DPI PNG for
heatmaps) for inclusion in the LaTeX thesis.

Why this approach: the dashboards are interactive Plotly HTML and cannot be embedded
in a print PDF. Re-exporting the *same* figure object via kaleido preserves the data
exactly (no re-running attacks) and gives vector output where it matters, so there is
no quality loss versus the on-screen dashboard.

Usage:
  python html_to_static.py INPUT.html OUTPUT.pdf [--png] [--width W] [--height H] [--scale S]
"""
import argparse
import json
import sys
from pathlib import Path

import plotly.io as pio


def extract_figure(html: str) -> dict:
    """Pull the (data, layout) passed to Plotly.newPlot(...) out of the HTML."""
    marker = "Plotly.newPlot("
    i = html.find(marker)
    if i < 0:
        raise ValueError("no Plotly.newPlot call found")
    j = i + len(marker)
    # Args: "div-id", [data], {layout}, {config}. Skip the quoted id first.
    q0 = html.index('"', j)
    q1 = html.index('"', q0 + 1)
    dec = json.JSONDecoder()
    k = _skip(html, q1 + 1)
    data, k = dec.raw_decode(html, k)      # the data array
    k = _skip(html, k)
    layout, _ = dec.raw_decode(html, k)    # the layout object
    return {"data": data, "layout": layout}


def _skip(s: str, k: int) -> int:
    while s[k] in ", \n\r\t":
        k += 1
    return k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--png", action="store_true", help="raster PNG instead of vector PDF")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--scale", type=float, default=3.0, help="raster upscaling (PNG only)")
    args = ap.parse_args()

    html = Path(args.input).read_text(encoding="utf-8")
    fig = pio.from_json(json.dumps(extract_figure(html)))

    # Force a clean print theme: white paper, dark text (dashboards use a dark UI).
    fig.update_layout(template="plotly_white", paper_bgcolor="white",
                      plot_bgcolor="white", font_color="#222")

    out = Path(args.output)
    fmt = "png" if args.png else "pdf"
    kwargs = dict(format=fmt, width=args.width, height=args.height)
    if args.png:
        kwargs["scale"] = args.scale
    fig.write_image(str(out), **kwargs)
    print(f"wrote {out} ({fmt}, {args.width}x{args.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
