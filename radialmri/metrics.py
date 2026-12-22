"""NRMSE and SSIM on magnitude images (Section 2 of the proposal)."""
import numpy as np
from skimage.metrics import structural_similarity


def best_scale(img: np.ndarray, ref: np.ndarray) -> float:
    """Scalar a minimising ||a |img| - |ref|||_2."""
    m, r = np.abs(img), np.abs(ref)
    return float(np.vdot(m, r).real / np.vdot(m, m).real)


def fit(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Magnitude of img, scaled to match |ref|."""
    return best_scale(img, ref) * np.abs(img)


def nrmse(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Over the whole image, or over the mask only (with the scalar fitted there)."""
    if mask is not None:
        img, ref = img[mask], ref[mask]
    r = np.abs(ref)
    return float(np.linalg.norm(fit(img, r) - r) / np.linalg.norm(r))


def ssim(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean SSIM over the whole image, or the mean of the SSIM map inside the mask."""
    m, r = np.abs(img), np.abs(ref)
    scale = best_scale(m, r) if mask is None else best_scale(m[mask], r[mask])
    mean, ssim_map = structural_similarity(scale * m, r, data_range=float(r.max()), full=True)
    return float(mean if mask is None else ssim_map[mask].mean())
