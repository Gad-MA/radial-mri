"""Radial GRE and matching Cartesian GRE, adapted from the PyPulseq examples.

Originals are kept unmodified in examples/ (write_radial_gre.py, write_gre.py;
https://github.com/imr-framework/pypulseq, MIT License).

Both sequences share one excitation, one readout gradient, one spoiler scheme and
the same number of dummy TRs, so the only difference is the k-space trajectory.
Compared with the upstream Cartesian example this changes: slew limit 150 -> 120,
RF pulse 3 -> 4 ms, readout 3.2 -> 1.28 ms, spoiler as in the radial example,
dummy TRs added, and the prephaser shifted by half a sample so that one ADC
sample falls exactly on k = 0 (as the radial example already does). Compared with
the upstream radial example: FOV 260 -> 256 mm and more dummy TRs (see config.py).
"""
import numpy as np
import pypulseq as pp

from .config import Protocol


def _ceil_raster(t: float, raster: float) -> float:
    # The small tolerance stops float noise from adding a whole raster step.
    return np.ceil(t / raster - 1e-6) * raster


class _Parts:
    """RF pulse, gradients, ADC and delays used by both sequences."""

    def __init__(self, p: Protocol):
        self.system = pp.Opts(
            max_grad=p.max_grad, grad_unit='mT/m',
            max_slew=p.max_slew, slew_unit='T/m/s',
            rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=10e-6,
        )
        s = self.system
        self.rf, self.gz, _ = pp.make_sinc_pulse(
            flip_angle=np.deg2rad(p.flip_deg), duration=4e-3,
            slice_thickness=p.slice_thickness, apodization=0.5, time_bw_product=4,
            system=s, return_gz=True, delay=s.rf_dead_time, use='excitation',
        )
        self.gx = pp.make_trapezoid('x', flat_area=p.n * p.dk, flat_time=p.readout, system=s)
        self.adc = pp.make_adc(p.n, duration=self.gx.flat_time, delay=self.gx.rise_time, system=s)
        # ADC samples sit at dwell centres; the extra -dk/2 puts sample n/2 on k = 0.
        self.gx_pre = pp.make_trapezoid('x', area=-self.gx.area / 2 - p.dk / 2, duration=2e-3, system=s)
        self.gz_reph = pp.make_trapezoid('z', area=-self.gz.area / 2, duration=2e-3, system=s)
        self.gx_spoil = pp.make_trapezoid('x', area=0.5 * p.n * p.dk, system=s)
        self.gz_spoil = pp.make_trapezoid('z', area=4 / p.slice_thickness, system=s)

        rf_to_end = pp.calc_duration(self.gz, self.rf) - self.rf.delay - pp.calc_rf_center(self.rf)[0]
        self.te_delay = _ceil_raster(
            p.te - rf_to_end - pp.calc_duration(self.gx_pre) - pp.calc_duration(self.gx) / 2,
            s.grad_raster_time)
        self.tr_delay = _ceil_raster(
            p.tr - pp.calc_duration(self.gz, self.rf) - pp.calc_duration(self.gx_pre)
            - pp.calc_duration(self.gx) - self.te_delay,
            s.grad_raster_time)
        assert self.te_delay >= 0, 'TE too short'
        assert self.tr_delay >= pp.calc_duration(self.gx_spoil, self.gz_spoil), 'TR too short'


class _RfSpoiler:
    """Quadratic RF phase cycling; the ADC phase follows the RF phase."""

    def __init__(self, increment: float):
        self.increment, self.inc, self.phase = increment, 0.0, 0.0

    def apply(self, rf, adc):
        rf.phase_offset = adc.phase_offset = np.deg2rad(self.phase)
        self.inc = (self.inc + self.increment) % 360
        self.phase = (self.phase + self.inc) % 360


def _finish(seq: pp.Sequence, p: Protocol, name: str) -> pp.Sequence:
    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(f'{name}: timing check failed\n' + '\n'.join(map(str, errors)))
    seq.set_definition('FOV', [p.fov, p.fov, p.slice_thickness])
    seq.set_definition('Name', name)
    return seq


def spoke_angles(p: Protocol) -> np.ndarray:
    """Uniform angles over pi."""
    return np.arange(p.n_spokes) * np.pi / p.n_spokes


def radial_gre(p: Protocol) -> pp.Sequence:
    g, spoil = _Parts(p), _RfSpoiler(p.rf_spoil_inc)
    seq = pp.Sequence(g.system)
    for i in range(-p.n_dummy, p.n_spokes):
        phi = np.pi / p.n_spokes * i
        spoil.apply(g.rf, g.adc)
        seq.add_block(g.rf, g.gz)
        seq.add_block(*pp.rotate(g.gx_pre, g.gz_reph, angle=phi, axis='z'))
        seq.add_block(pp.make_delay(g.te_delay))
        readout = (g.gx, g.adc) if i >= 0 else (g.gx,)
        seq.add_block(*pp.rotate(*readout, angle=phi, axis='z'))
        seq.add_block(*pp.rotate(g.gx_spoil, g.gz_spoil, pp.make_delay(g.tr_delay), angle=phi, axis='z'))
    return _finish(seq, p, 'gre_radial')


def cartesian_gre(p: Protocol) -> pp.Sequence:
    g, spoil = _Parts(p), _RfSpoiler(p.rf_spoil_inc)
    seq = pp.Sequence(g.system)
    ky = (np.arange(p.n) - p.n // 2) * p.dk
    for i in range(-p.n_dummy, p.n):
        area = ky[max(i, 0)]
        spoil.apply(g.rf, g.adc)
        gy_pre = pp.make_trapezoid('y', area=area, duration=pp.calc_duration(g.gx_pre), system=g.system)
        gy_rew = pp.make_trapezoid('y', area=-area, duration=pp.calc_duration(g.gx_pre), system=g.system)
        seq.add_block(g.rf, g.gz)
        seq.add_block(g.gx_pre, gy_pre, g.gz_reph)
        seq.add_block(pp.make_delay(g.te_delay))
        seq.add_block(*((g.gx, g.adc) if i >= 0 else (g.gx,)))
        seq.add_block(pp.make_delay(g.tr_delay), g.gx_spoil, gy_rew, g.gz_spoil)
    return _finish(seq, p, 'gre_cartesian')
