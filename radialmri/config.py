"""Acquisition parameters (Section 4 of the proposal)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    n: int = 64                    # matrix (n x n)
    n_spokes: int = 100            # Nyquist ~ pi/2 * n, rounded to a multiple of 4
    fov: float = 256e-3            # m
    flip_deg: float = 10.0
    te: float = 8e-3               # s
    tr: float = 20e-3              # s
    slice_thickness: float = 3e-3  # m
    readout: float = 1.28e-3       # s, ADC duration (radial example default)
    # Dummy TRs before the first ADC. The PyPulseq radial example uses 20, but CSF
    # (T1 up to 4.3 s) approaches steady state with T1* ~ 1 s ~ 50 TR here, so with
    # 20 the k = 0 signal still falls by a third during the scan. 250 is ~5 T1*.
    n_dummy: int = 250
    max_grad: float = 28           # mT/m
    max_slew: float = 120          # T/m/s
    rf_spoil_inc: float = 117.0    # degrees

    @property
    def dk(self) -> float:
        """k-space sample spacing in 1/m."""
        return 1 / self.fov


# Undersampling factors; factor R keeps every R-th spoke, so the sets are nested.
FACTORS = (1, 2, 4)

PROTOCOLS = {
    64: Protocol(n=64, n_spokes=100),
    128: Protocol(n=128, n_spokes=200),
}
