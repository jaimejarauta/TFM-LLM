# Figure tooling

## `html_to_static.py` — interactive dashboard → print-ready figure

The analysis pipeline emits **interactive Plotly HTML** dashboards
(`merged_results/html/heatmap_*.html`, `embeddings_*.html`). Those cannot be
embedded in a print PDF, so this script re-renders the *same* figure object to a
static image with no loss of quality:

- it extracts the `data`/`layout` passed to `Plotly.newPlot(...)` straight out of
  the HTML (so the attacks do **not** need to be re-run), and
- re-exports via `kaleido` to **vector PDF** (ideal for line/scatter and the
  heatmap) or **high-DPI PNG** (`--png --scale 3`, smaller files for dense
  scatter dashboards).

### Setup (uv, Windows)

```sh
uv venv .venv
uv pip install --python .venv/Scripts/python.exe plotly kaleido
```

`kaleido` 1.x downloads a headless Chromium on first run automatically.

### Regenerate the figures used in Chapter 9

```sh
python tools/html_to_static.py \
  ../TFM-individual/merged_results/html/heatmap_A3_ind_trsf25_resumed.html \
  Images/heatmap_branchA2.pdf --width 1400 --height 900

python tools/html_to_static.py \
  ../TFM-individual/merged_results/html/embeddings_A3_ind_trsf25_resumed.html \
  Images/umap_branchA2.png --png --width 1200 --height 950 --scale 3
```

The `_A3_` in the source filename is the on-disk artifact name; in the article
this run is reported as **Branch A2** (the crashed former A1 was dropped and the
branches renumbered).
