"""Checks of our own glue code. Run with: python -m pytest"""
import numpy as np
import pytest
import sigpy as sp

from radialmri import metrics, recon
from radialmri.config import FACTORS, PROTOCOLS
from radialmri.sequences import cartesian_gre, radial_gre, spoke_angles
from run_experiments import find_orientation

P = PROTOCOLS[64]


@pytest.fixture(scope='module')
def sequences():
    return {'radial': radial_gre(P), 'cartesian': cartesian_gre(P)}


def ideal_coord(p=P):
    """Design trajectory in SigPy order (ky, kx), cycles per FOV."""
    r = np.arange(p.n) - p.n // 2
    phi = spoke_angles(p)[:, None]
    return np.stack([r * np.sin(phi), r * np.cos(phi)], axis=-1)


# --- sequences ---------------------------------------------------------------

@pytest.mark.parametrize('n', sorted(PROTOCOLS))
def test_nyquist_and_nesting(n):
    p = PROTOCOLS[n]
    assert p.n_spokes == pytest.approx(np.pi / 2 * n, rel=0.01)
    assert p.n_spokes % max(FACTORS) == 0
    full = spoke_angles(p)
    for r in FACTORS:  # every subset must still be uniform over pi
        assert np.allclose(np.diff(full[::r]), np.pi / len(full[::r]))


@pytest.mark.parametrize('name', ['radial', 'cartesian'])
def test_te_tr_and_hardware_limits(sequences, name):
    seq = sequences[name]
    _, _, t_exc, _, t_adc = seq.calculate_kspace()
    t_exc, t_adc = np.asarray(t_exc), np.asarray(t_adc).reshape(-1, P.n)
    assert np.allclose(np.diff(t_exc), P.tr, atol=1e-9)
    # Echo = the ADC sample on k = 0, half a dwell after the readout centre.
    echo = t_adc[:, P.n // 2] - t_exc[P.n_dummy:]
    assert np.allclose(echo, P.te + P.readout / P.n / 2, atol=1.1e-5)

    gamma = 42.576e6
    waves = seq.waveforms_and_times()[0]
    for t, g in (w for w in waves[:3] if w.size):
        assert np.abs(g.real).max() / gamma * 1e3 <= P.max_grad + 1e-6
        dt = np.diff(t.real)
        slew = np.diff(g.real)[dt > 1e-9] / dt[dt > 1e-9] / gamma
        assert np.abs(slew).max() <= P.max_slew * 1.001


def test_radial_trajectory(sequences):
    k = np.asarray(sequences['radial'].calculate_kspace()[0])[:2].T.reshape(P.n_spokes, P.n, 2)
    assert np.allclose(recon.to_sigpy_coord(k, P.fov), ideal_coord(), atol=1e-2)


def test_cartesian_trajectory(sequences):
    k = np.asarray(sequences['cartesian'].calculate_kspace()[0])[:2].T.reshape(P.n, P.n, 2) * P.fov
    grid = np.arange(P.n) - P.n // 2
    assert np.allclose(k[..., 0], grid[None, :], atol=1e-2)
    assert np.allclose(k[..., 1], grid[:, None], atol=1e-2)


# --- reconstruction ----------------------------------------------------------

def test_ramp_dcf_equals_sampling_area():
    """Ramp weights times pi/Ns must sum to the area of the sampled disc."""
    coord = ideal_coord()
    w = recon.dcf_ramp(coord)
    assert (w > 0).all()
    assert w.sum() * np.pi / P.n_spokes == pytest.approx(np.pi * (P.n / 2) ** 2, rel=0.01)


def smooth_object(n=64):
    """Off-centre, asymmetric and band-limited, so orientation errors are visible."""
    y, x = np.mgrid[:n, :n] - n // 2
    blob = lambda cx, cy, s: np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))
    return (blob(0, 0, 9) + 0.6 * blob(12, 5, 3) - 0.3 * blob(-6, 10, 3)).astype(np.complex64)


@pytest.mark.parametrize('dcf', [recon.dcf_ramp, lambda c: recon.dcf_pipe_menon(c, 64)])
def test_gridding_recovers_object_and_orientation(dcf):
    """No DCF is exact here: with one sample per 1/FOV along the spoke, the steep
    ramp around k = 0 is integrated only approximately, which leaves a smooth
    offset. So check orientation and a clear gain over no DCF, not a tiny error.
    """
    truth, coord = smooth_object(), ideal_coord()
    data = sp.nufft(truth, coord)
    img = recon.gridding(data, coord, dcf(coord), 64)
    err = metrics.nrmse(img, truth)
    assert find_orientation(img, truth) == 0
    assert err < 0.2
    assert err < 0.4 * metrics.nrmse(recon.gridding(data, coord, recon.dcf_none(coord), 64), truth)


def test_gridding_and_fft_share_axes():
    """The NUFFT adjoint and the reference FFT must use the same sign and axis order."""
    truth = smooth_object()
    grid = np.arange(64) - 32
    ky, kx = np.meshgrid(grid, grid, indexing='ij')
    kspace = sp.nufft(truth, np.stack([ky, kx], axis=-1).astype(float))
    assert metrics.nrmse(recon.cartesian_fft(kspace), truth) < 0.01


def test_cs_converges_and_zero_above_lambda_max():
    truth, coord = smooth_object(), ideal_coord()[::4]
    data = sp.nufft(truth, coord)
    lam_max = recon.lambda_max(data, coord, 64)
    assert np.abs(recon.cs_wavelet(data, coord, 1.05 * lam_max, 64)).max() < 1e-3
    lam = 1e-3 * lam_max
    short, long = (recon.cs_objective(recon.cs_wavelet(data, coord, lam, 64, it), data, coord, lam)
                   for it in (300, 1200))
    assert short <= 1.02 * long


# --- metrics -----------------------------------------------------------------

def test_metrics_ignore_scale_and_phase():
    ref = np.abs(smooth_object())
    assert metrics.nrmse(3 * ref * np.exp(1j), ref) == pytest.approx(0, abs=1e-6)
    assert metrics.ssim(3 * ref, ref) == pytest.approx(1, abs=1e-6)


def test_nrmse_scale_is_optimal():
    rng = np.random.default_rng(0)
    ref, img = rng.random((8, 8)), rng.random((8, 8))
    best = metrics.nrmse(img, ref)
    for a in np.linspace(0, 3, 50):
        assert best <= np.linalg.norm(a * img - ref) / np.linalg.norm(ref) + 1e-12
