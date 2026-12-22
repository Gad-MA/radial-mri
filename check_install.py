"""Step 1 of the proposal: run each package's own example.

PyPulseq: the two unmodified example scripts in examples/.
MRzero:   its default phantom and simulate() on PyPulseq's Cartesian GRE example.
SigPy:    NUFFT, Pipe-Menon DCF and gridding of a Shepp-Logan phantom.
"""
import importlib.util
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sigpy as sp
import sigpy.mri as mr

from radialmri.metrics import nrmse

ROOT = Path(__file__).resolve().parent


def example(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'examples' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def main():
    for package in ('pypulseq', 'MRzeroCore', 'sigpy', 'torch', 'numpy', 'scikit-image'):
        print(f'{package:13s} {version(package)}')

    print('\nPyPulseq: write_radial_gre.py')
    example('write_radial_gre')()
    print('PyPulseq: write_gre.py')
    gre = example('write_gre')()

    print('\nMRzero: simulate the Cartesian example')
    import MRzeroCore as mr0
    from radialmri.simulate import load_phantom
    phantom = load_phantom(64)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'gre.seq')
        gre.write(path)
        signal, kspace = mr0.util.simulate(path, phantom)
    print(f'  signal {tuple(signal.shape)}, k-space {tuple(kspace.shape)}')

    print('\nSigPy: radial Shepp-Logan')
    n = 64
    coord = mr.radial((100, n, 2), (n, n), golden=False)
    truth = sp.shepp_logan((n, n)).astype(np.complex64)
    data = sp.nufft(truth, coord)
    dcf = mr.pipe_menon_dcf(coord, img_shape=(n, n), show_pbar=False)
    image = sp.nufft_adjoint(data * dcf, coord, oshape=(n, n))
    print(f'  Pipe-Menon gridding NRMSE against the phantom: {nrmse(image, truth):.3f}')


if __name__ == '__main__':
    main()
