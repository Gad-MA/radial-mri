"""Robustness checks quoted in the report (64 x 64). Writes results/checks.json.

1. Is MRzero's default accuracy (1e-3) enough?
2. Does the radial signal agree with the Cartesian reference in k-space?
3. How much does Pipe-Menon depend on its iteration count?
4. Has CS converged after 300 iterations?
5. Where is the gridding error, and would readout oversampling remove it? This uses
   data resampled from the Cartesian reference, not a new Bloch simulation.
"""
import json
from pathlib import Path

import numpy as np
import sigpy as sp

from radialmri import metrics, recon
from radialmri.config import PROTOCOLS
from radialmri.sequences import cartesian_gre, radial_gre, spoke_angles
from radialmri.simulate import load_phantom, object_mask, simulate


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    p = PROTOCOLS[64]
    n = p.n
    phantom = load_phantom(n)
    brain = object_mask(phantom, p)
    rad, k = simulate(radial_gre(p), p, phantom, 'radial')
    cart, _ = simulate(cartesian_gre(p), p, phantom, 'cartesian')
    coord = recon.to_sigpy_coord(k, p.fov)
    ref = recon.cartesian_fft(cart)
    out = {}

    fine, _ = simulate(radial_gre(p), p, phantom, 'radial_fine', accuracy=1e-5)
    out['signal_change_accuracy_1e-3_vs_1e-5'] = relative(rad, fine)

    predicted = sp.nufft(ref, coord)
    scale = np.vdot(predicted, rad) / np.vdot(predicted, predicted)
    out['radial_vs_cartesian_kspace_mismatch'] = relative(rad, scale * predicted)

    out['pipe_menon_iterations'] = {}
    for it in (10, 30, 100, 300):
        img = recon.gridding(rad, coord, recon.dcf_pipe_menon(coord, n, it), n)
        out['pipe_menon_iterations'][it] = dict(
            nrmse=metrics.nrmse(img, ref), nrmse_brain=metrics.nrmse(img, ref, brain))

    out['cs_relative_change_300_vs_2000_iterations'] = {}
    for r in (1, 2, 4):
        s, c = rad[::r], coord[::r]
        lam = 1e-5 * recon.lambda_max(s, c, n)
        out['cs_relative_change_300_vs_2000_iterations'][s.shape[0]] = relative(
            recon.cs_wavelet(s, c, lam, n, 300), recon.cs_wavelet(s, c, lam, n, 2000))

    img = metrics.fit(recon.gridding(rad, coord, recon.dcf_ramp(coord), n), ref)
    error = (img - np.abs(ref)) ** 2
    axis = np.arange(n) - n // 2
    outside = np.hypot(*np.meshgrid(axis, axis)) >= n / 2
    out['ramp_error_share_outside_circular_fov'] = float(error[outside].sum() / error.sum())

    out['ramp_nrmse_by_readout_oversampling'] = {}
    for factor in (1, 2):
        radius = (np.arange(n * factor) - n * factor // 2) / factor
        result = {}
        for r in (1, 2, 4):
            phi = spoke_angles(p)[::r, None]
            c = np.stack([radius * np.sin(phi), radius * np.cos(phi)], axis=-1)
            # dcf_ramp assumes unit sample spacing, so rescale to it.
            img = recon.gridding(sp.nufft(ref, c), c, recon.dcf_ramp(c * factor), n)
            result[p.n_spokes // r] = dict(nrmse=metrics.nrmse(img, ref),
                                           nrmse_brain=metrics.nrmse(img, ref, brain))
        out['ramp_nrmse_by_readout_oversampling'][factor] = result

    path = Path(__file__).resolve().parent / 'results' / 'checks.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(path.read_text())


if __name__ == '__main__':
    main()
