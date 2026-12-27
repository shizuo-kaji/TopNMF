# TopNMF website

[Interactive demo](https://shizuo-kaji.github.io/TopNMF/) ·
[Online manual](https://shizuo-kaji.github.io/TopNMF/manual.html)

The [project README](../README.md) and [manual](../docs/README.md) supply the
Quickstart snippet, BibTeX entry, and documentation. `pages/build.py` compiles
the interactive page, manual chapters, search index, and link checks into
`dist/pages/`, stamping local CSS and JavaScript URLs with content hashes.

## Local preview

From the repository root:

```bash
python -m pip install -r pages/requirements.txt
python -X utf8 pages/build.py
python -X utf8 -m http.server 8000 --bind 127.0.0.1 --directory dist/pages
```

Open `http://127.0.0.1:8000/`. All four interactive tabs run paired `Float64Array`
Adam optimizations directly in the browser via a Web Worker (`solver.js` and
`worker.js`), with a main-thread fallback if opened from disk (`file://`).

## Regenerate data and figures

To regenerate `pages/site_data.json` (requires TopNMF installed):

```bash
python -X utf8 pages/data.py
```

To regenerate the wide and mobile SVGs in `docs/images/` (uses only the Python
standard library):

```bash
python -X utf8 pages/figure.py
```

## Publishing

In **Settings → Pages**, set the source to **GitHub Actions**. The workflow
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) checks JS
syntax for every file in `pages/*.js`, builds `dist/pages/`, validates all links
and anchors, and deploys from `main`.
