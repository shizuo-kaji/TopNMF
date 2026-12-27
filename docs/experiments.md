# Notebooks and videos

[Manual](README.md) · Previous: [Evaluation and benchmarks](evaluation.md)

## Experiment notebooks

| Notebook | Data and question |
| --- | --- |
| [1D signals](../notebook/1DSignal.ipynb) | Recover a cosine, triangle, and ramp from mixtures, then locate Gaussian peaks in noisy mixtures |
| [Periodicity sensitivity](../notebook/Periodicity_sensitivity.ipynb) | Sweep the PerS weight on clean and noisy synthetic mixtures with paired zero-weight controls |
| [2D images](../notebook/2DImage.ipynb) | Recover clipped bar mixtures and five jamo shared across six Hangul glyphs |
| [Edge-weighted graphs](../notebook/Edge-weighted_Graph.ipynb) | Recover three overlapping cliques and fit the 2012 SocioPatterns high-school contact network |
| [Weather](../notebook/Weather_diurnal.ipynb) | Fit weekly temperature profiles from six cities and inspect diurnal harmonics |
| [Incomplete observations](../notebook/Topological_inpainting.ipynb) | Recover rings, discs, Hangul jamo, and respiration windows with missing entries; evaluate rank and weight selection |

Run each notebook from the repository root or `notebook/` with the project
Python environment after installing `.[notebook]`. Generated figures and CSV
tables are written under `notebook/output/`. Setting `SHOW_MONITOR = True`
enables live `FitMonitor` plots during a representative fit. For small
matrices, limiting native numerical libraries to a single CPU thread avoids
thread-contention overhead.

## Solver comparison

Reproduce the solver comparison across periodic signals, smooth peaks, and
Hangul glyphs with:

```bash
python notebook/compare_optimizers.py --steps 5000 --seeds 0 1 2 --cases periodic tv hangul
python notebook/compare_optimizers.py --steps 5000 --seeds 0 1 2 --cases periodic hangul --solvers variable_projection --joint-warmup 250
```

Final iterates after 5,000 updates on one CPU thread (periodic mixture averaged
over three seeds; deterministic initialization on the Hangul glyphs):

| Update | Periodic objective | Periodic training RMSE | Periodic atom recovery | Glyph objective | Glyph training RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint Adam | 5.004e-6 | 0.000693 | 0.993978 | 2.953e-5 | 0.004061 |
| Scaled gradient | 3.451e-6 | 0.000550 | 0.999986 | 8.207e-6 | 0.002227 |
| Variable projection | 3.435e-6 | 0.000557 | 0.999997 | 3.763e-3 | 0.059527 |
| Variable projection (250 joint warm-up) | 5.371e-6 | 0.000643 | 0.990368 | 1.519e-5 | 0.002845 |

## Optimization videos

`FitVideoRecorder` records compact basis snapshots during fitting and streams
caption-free H.264 MP4 videos (install `pip install -e ".[video]"`):

```python
from TopNMF.visualization import FitVideoRecorder

recorder = FitVideoRecorder(
    interval=10,
    component_shape=(64, 64),
    columns=5,
    filtration=model.regularizers[0].filtration,
)
model.fit(X, callback=recorder)
recorder.capture_final(model)
recorder.save(
    "optimization.mp4",
    fps=24,
    frame_size=(1920, 1080),
    show_basis=True,
    show_pd=True,
)
```

To export the Hangul glyph evolution video (5,000 updates followed by optional
refinement, using the shared definitions in `notebook/hangul_example.py`), run:

```bash
python notebook/export_hangul_video.py
```

Pass `--no-pd`, `--no-basis`, `--polish-iter 0`, `--output`, `--fps`, or
`--font` to customize the export.
