# Radial MRI: Bloch simulation to reconstruction

Team 15, Medical Imaging I (SBE 4120 / SBEG 473), Fall 2026.

PyPulseq designs a radial GRE and a matching Cartesian GRE, MRzero simulates both on a
numerical brain, and SigPy reconstructs them.

- **E1** compares no DCF, ramp DCF and Pipe–Menon DCF at the Nyquist number of spokes.
- **E2** compares gridding + DCF with wavelet compressed sensing at 1×, 2× and 4× undersampling.

The write-up is [report/report.pdf](report/report.pdf).

## Run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt

.venv/bin/python check_install.py                  # each package's own example
.venv/bin/python -m pytest                         # tests of our code
.venv/bin/python run_experiments.py                # 64 x 64, about 1 min
.venv/bin/python run_experiments.py --matrix 128   # 128 x 128, about 3 min
.venv/bin/python run_experiments.py --dummies 20   # effect of too few dummy TRs
.venv/bin/python checks.py                         # robustness checks
.venv/bin/python report_tables.py                  # LaTeX tables from the CSVs
cd report && latexmk -pdf report.tex
```

The phantom (from the MRzero repository) is downloaded to `data/` on first use. Simulated
signals are cached there; `--no-cache` forces a new simulation.

## Layout

| Path | Contents |
|---|---|
| `radialmri/config.py` | acquisition parameters |
| `radialmri/sequences.py` | radial and Cartesian GRE, adapted from the PyPulseq examples |
| `radialmri/simulate.py` | phantom and MRzero simulation |
| `radialmri/recon.py` | FFT, DCFs, gridding, CS |
| `radialmri/metrics.py` | NRMSE and SSIM |
| `radialmri/figures.py` | all figures |
| `examples/` | the two PyPulseq example scripts, unmodified (MIT License) |
| `results/<matrix>/` | figures, `metrics.csv`, `lambda_sweep.csv`, `images.npz` |

## Differences from the proposal

- **250 dummy TRs instead of the example's 20.** With 20, the signal drifts by 34 % during the
  radial scan, so radial and reference contrast do not match.
- **The Cartesian sequence uses the radial example's RF pulse, readout and spoilers**, so that the
  two sequences differ only in trajectory.
- **Added:** brain-only metrics, a λ = 0 control for CS, a resolution limit, and the 128×128 repeat.
