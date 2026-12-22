"""Reconstruction with SigPy: FFT reference, DCFs, gridding, wavelet CS.

Images are indexed [y, x]. Coordinates follow SigPy: shape (..., 2), ordered
(ky, kx), in cycles per FOV, i.e. in the range [-n/2, n/2].
"""
import numpy as np
import sigpy as sp
import sigpy.mri as mr

WAVELET = 'db4'


def to_sigpy_coord(kspace: np.ndarray, fov: float) -> np.ndarray:
    """(..., [kx, ky, ...]) in 1/m -> (..., [ky, kx]) in cycles per FOV."""
    return np.stack([kspace[..., 1], kspace[..., 0]], axis=-1) * fov


def cartesian_fft(kspace: np.ndarray) -> np.ndarray:
    """Centred inverse FFT of an [ky, kx] matrix."""
    return sp.ifft(kspace)


# --- density compensation ----------------------------------------------------

def dcf_none(coord: np.ndarray) -> np.ndarray:
    return np.ones(coord.shape[:-1])


def dcf_ramp(coord: np.ndarray) -> np.ndarray:
    """w = |k| with a non-zero centre weight, in units of the sample spacing.

    With Ns diametral spokes a sample at radius k owns an area pi*k/Ns. The Ns
    centre samples share a disc of radius 1/2, i.e. pi/(4 Ns) each, which is the
    ramp evaluated at |k| = 1/4.
    """
    radius = np.linalg.norm(coord, axis=-1)
    return np.where(radius < 0.25, 0.25, radius)


def dcf_pipe_menon(coord: np.ndarray, n: int, max_iter: int = 30) -> np.ndarray:
    """sigpy.mri.pipe_menon_dcf with its default kernel and iteration count."""
    return mr.pipe_menon_dcf(coord, img_shape=(n, n), max_iter=max_iter, show_pbar=False)


# --- reconstruction ----------------------------------------------------------

def gridding(signal: np.ndarray, coord: np.ndarray, dcf: np.ndarray, n: int) -> np.ndarray:
    """m = F_NU^H (w * s)."""
    return sp.nufft_adjoint(signal * dcf, coord, oshape=(n, n))


def lambda_max(signal: np.ndarray, coord: np.ndarray, n: int) -> float:
    """Smallest lambda for which the CS solution is identically zero."""
    wavelet = sp.linop.Wavelet((n, n), wave_name=WAVELET)
    return float(np.abs(wavelet(sp.nufft_adjoint(signal, coord, oshape=(n, n)))).max())


def cs_wavelet(signal: np.ndarray, coord: np.ndarray, lam: float, n: int,
               max_iter: int = 300) -> np.ndarray:
    """argmin_m 1/2 ||F_NU m - s||^2 + lam ||W m||_1, single coil (unit sensitivity)."""
    np.random.seed(0)  # SigPy's step-size estimate starts from a random vector
    maps = np.ones((1, n, n), dtype=np.complex64)
    app = mr.app.L1WaveletRecon(
        signal[None].astype(np.complex64), maps, lam, coord=coord.astype(np.float32),
        wave_name=WAVELET, max_iter=max_iter, show_pbar=False,
    )
    return app.run()


def cs_objective(img: np.ndarray, signal: np.ndarray, coord: np.ndarray, lam: float) -> float:
    n = img.shape[0]
    residual = sp.nufft(img, coord) - signal
    wavelet = sp.linop.Wavelet((n, n), wave_name=WAVELET)
    return float(0.5 * np.linalg.norm(residual) ** 2 + lam * np.abs(wavelet(img)).sum())
