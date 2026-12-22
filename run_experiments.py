"""Run the full pipeline: sequences -> Bloch simulation -> E1 (DCF) -> E2 (CS).

    python run_experiments.py                # 64 x 64
    python run_experiments.py --matrix 128   # 128 x 128
    python run_experiments.py --dummies 20   # PyPulseq's default number of dummy TRs

Writes figures, metrics.csv, lambda_sweep.csv, summary.json and images.npz to
results/<matrix>/ (results/<matrix>_dummies<n>/ with --dummies).
"""
import argparse
import csv
import dataclasses
import json
from pathlib import Path

import numpy as np

from radialmri import figures, metrics, recon
from radialmri.config import FACTORS, PROTOCOLS
from radialmri.sequences import cartesian_gre, radial_gre
from radialmri.simulate import load_phantom, object_mask, simulate

ROOT = Path(__file__).resolve().parent

# CS regularisation, as fractions of lambda_max (above which the image is zero).
LAMBDA_FRACTIONS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)

# DCF used for "gridding + DCF" in E2. Fixed in advance rather than picked from
# the results; the Pipe-Menon numbers are written to metrics.csv as well.
E2_DCF = 'ramp'


def dihedral(img: np.ndarray, code: int) -> np.ndarray:
    """One of the 8 flips/rotations of a square image; code 0 is the identity."""
    img = np.rot90(img, code % 4)
    return img.T if code >= 4 else img


def find_orientation(img: np.ndarray, ref: np.ndarray) -> int:
    return min(range(8), key=lambda c: metrics.nrmse(dihedral(img, c), ref))


def disc_limited(kspace: np.ndarray) -> np.ndarray:
    """Reference with the k-space corners removed: the part of k-space spokes cover."""
    n = kspace.shape[0]
    k = np.arange(n) - n // 2
    ky, kx = np.meshgrid(k, k, indexing='ij')
    return recon.cartesian_fft(kspace * (np.hypot(kx, ky) <= n / 2))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--matrix', type=int, default=64, choices=sorted(PROTOCOLS))
    parser.add_argument('--dummies', type=int, help='override the number of dummy TRs')
    parser.add_argument('--no-cache', action='store_true', help='re-run the Bloch simulation')
    args = parser.parse_args()

    p = PROTOCOLS[args.matrix]
    n, suffix = p.n, ''
    if args.dummies is not None:
        p, suffix = dataclasses.replace(p, n_dummy=args.dummies), f'_dummies{args.dummies}'
    out = ROOT / 'results' / f'{n}{suffix}'
    out.mkdir(parents=True, exist_ok=True)

    # --- data: both sequences on the same phantom
    print(f'Simulating {n}x{n}, {p.n_spokes} spokes')
    phantom = load_phantom(n)
    seq_rad, seq_cart = radial_gre(p), cartesian_gre(p)  # raise if the timing check fails
    sig_rad, k_rad = simulate(seq_rad, p, phantom, f'radial{suffix}', use_cache=not args.no_cache)
    sig_cart, k_cart = simulate(seq_cart, p, phantom, f'cartesian{suffix}', use_cache=not args.no_cache)
    coord = recon.to_sigpy_coord(k_rad, p.fov)

    # --- Cartesian reference
    reference = recon.cartesian_fft(sig_cart)
    brain = object_mask(phantom, p)
    centre = np.abs(sig_rad[:, n // 2])
    drift = float(1 - centre[-1] / centre[0])
    print(f'  k = 0 signal change over the radial scan: {drift:.2%}')
    rows = []

    def record(experiment, method, spokes, img, **extra):
        row = dict(experiment=experiment, method=method, spokes=spokes,
                   nrmse=metrics.nrmse(img, reference), ssim=metrics.ssim(img, reference),
                   nrmse_brain=metrics.nrmse(img, reference, brain),
                   ssim_brain=metrics.ssim(img, reference, brain),
                   lambda_fraction=extra.get('lam', ''))
        rows.append(row)
        print(f"  {experiment:5s} {method:20s} {spokes!s:>4} spokes  NRMSE {row['nrmse']:.4f}  SSIM {row['ssim']:.4f}  "
              f"brain only {row['nrmse_brain']:.4f} / {row['ssim_brain']:.4f}")
        return row

    record('floor', 'reference, k disc', '-', disc_limited(sig_cart))

    # --- E1: density compensation at the Nyquist number of spokes
    print('E1: density compensation')
    dcfs = {
        'none': recon.dcf_none(coord),
        'ramp': recon.dcf_ramp(coord),
        'pipe-menon': recon.dcf_pipe_menon(coord, n),
    }
    raw = {name: recon.gridding(sig_rad, coord, w, n) for name, w in dcfs.items()}

    # Orientation is determined once, here, and reused for every radial image.
    orientation = find_orientation(raw['ramp'], reference)
    print(f'  orientation code {orientation} (0 = already aligned with the reference)')
    e1 = {name: dihedral(img, orientation) for name, img in raw.items()}
    for name, img in e1.items():
        record('E1', name, p.n_spokes, img)

    # --- E2: undersampling, gridding + DCF vs CS
    print('E2: undersampling')
    sweep, e2 = [], {}
    for r in FACTORS:
        s, c = sig_rad[::r], coord[::r]
        spokes = s.shape[0]
        for name, w in (('ramp', recon.dcf_ramp(c)), ('pipe-menon', recon.dcf_pipe_menon(c, n))):
            img = dihedral(recon.gridding(s, c, w, n), orientation)
            record('E2', f'gridding+{name}', spokes, img)
            if name == E2_DCF:
                e2['gridding', spokes] = img

        # Control: the same solver without the wavelet term. It separates the benefit of
        # solving the inverse problem from the benefit of the sparsity prior.
        img = dihedral(recon.cs_wavelet(s, c, 0.0, n), orientation)
        record('E2', 'least-squares', spokes, img, lam=0)

        lam_max = recon.lambda_max(s, c, n)
        best = None
        for frac in LAMBDA_FRACTIONS:
            img = dihedral(recon.cs_wavelet(s, c, frac * lam_max, n), orientation)
            err = metrics.nrmse(img, reference)
            sweep.append(dict(spokes=spokes, lambda_fraction=frac, lambda_value=frac * lam_max,
                              nrmse=err, ssim=metrics.ssim(img, reference)))
            if best is None or err < best[0]:
                best = (err, frac, img)
        e2['cs', spokes] = best[2]
        record('E2', 'cs', spokes, best[2], lam=best[1])

    # --- outputs
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'lambda_sweep.csv', sweep)
    np.savez_compressed(
        out / 'images.npz', reference=reference, brain=brain,
        **{f'e1_{k}': v for k, v in e1.items()},
        **{f'e2_{m}_{s}': v for (m, s), v in e2.items()})
    (out / 'summary.json').write_text(json.dumps(dict(
        matrix=n, spokes=[p.n_spokes // r for r in FACTORS], fov_m=p.fov, flip_deg=p.flip_deg,
        te_s=p.te, tr_s=p.tr, n_dummy=p.n_dummy, k0_drift=drift, orientation_code=orientation, e2_dcf=E2_DCF,
        wavelet=recon.WAVELET, lambda_fractions=LAMBDA_FRACTIONS), indent=2) + '\n')

    figures.phantom_maps(phantom, out / 'phantom.png')
    figures.trajectory(k_rad, k_cart, p, out / 'trajectory.png')
    figures.sequence_diagram(seq_rad, seq_cart, p, out / 'sequences.png')
    figures.dcf_profiles(coord, dcfs, out / 'dcf.png')
    figures.e1_panel(reference, e1, rows, out / 'e1_dcf.png')
    figures.e2_panel(reference, e2, rows, out / 'e2_undersampling.png')
    figures.e2_curves(rows, sweep, E2_DCF, out / 'e2_curves.png')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
