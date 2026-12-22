"""MRzero Bloch (phase distribution graph) simulation of PyPulseq sequences."""
import contextlib
import os
import time
import warnings
from pathlib import Path

import MRzeroCore as mr0
import numpy as np

from .config import Protocol

DATA = Path(__file__).resolve().parent.parent / 'data'


def load_phantom(n: int) -> mr0.VoxelGridPhantom:
    """MRzero's default numerical brain, scaled to n x n (downloaded once)."""
    DATA.mkdir(exist_ok=True)
    with contextlib.chdir(DATA), warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return mr0.util.load_phantom(size=(n, n))


def object_mask(phantom, p: Protocol) -> np.ndarray:
    """Where the phantom has signal, on the [y, x] reconstruction grid.

    The phantom covers 200 mm and the image 256 mm, so look up the phantom voxel
    nearest to each pixel centre. Voxel and pixel n//2 are both at the origin.
    """
    pd = phantom.PD[:, :, 0].numpy()
    voxel = float(phantom.size[0]) / p.n
    index = np.rint((np.arange(p.n) - p.n // 2) * p.fov / p.n / voxel).astype(int) + p.n // 2
    inside = (index >= 0) & (index < p.n)
    mask = np.zeros((p.n, p.n), dtype=bool)
    mask[np.ix_(inside, inside)] = pd[np.ix_(index[inside], index[inside])].T > 0
    return mask


def simulate(seq, p: Protocol, phantom, name: str, accuracy: float = 1e-3,
             use_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (signal, kspace) shaped [readout, sample] and [readout, sample, 2].

    kspace is (kx, ky) in 1/m, taken from MRzero rather than from the sequence
    design, so the reconstruction uses the trajectory that was actually simulated.
    The .seq file is kept, and results are cached until the sequence changes.
    """
    DATA.mkdir(exist_ok=True)
    seq_file = DATA / f'{name}_{p.n}.seq'
    npz_file = DATA / f'{name}_{p.n}.npz'
    seq.write(str(seq_file))
    text = seq_file.read_text()

    if use_cache and npz_file.exists():
        with np.load(npz_file) as d:
            if str(d['seq']) == text and float(d['accuracy']) == accuracy:
                return d['signal'], d['kspace']

    start = time.time()
    signal, kspace = mr0.util.simulate(str(seq_file), phantom, accuracy=accuracy)
    signal = signal.numpy().reshape(-1, p.n)
    kspace = kspace.numpy()[:, :2].reshape(-1, p.n, 2)
    print(f'  {name} {p.n}x{p.n}: {signal.shape[0]} readouts simulated in {time.time() - start:.1f} s')
    tmp = npz_file.with_suffix('.tmp.npz')
    np.savez(tmp, signal=signal, kspace=kspace, seq=text, accuracy=accuracy)
    os.replace(tmp, npz_file)
    return signal, kspace
