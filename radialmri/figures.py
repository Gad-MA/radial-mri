"""Figures for the report."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import metrics
from .config import FACTORS

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
ERROR_MAX = 0.3  # error maps are shown from 0 to 30 % of the reference maximum

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.edgecolor': '#c3c2b7',
    'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'lines.linewidth': 1.8, 'legend.frameon': False, 'savefig.dpi': 200,
})

DCF_LABEL = {'none': 'No DCF', 'ramp': 'Ramp |k|', 'pipe-menon': 'Pipe–Menon'}


def _show(ax, img, vmax, cmap='gray'):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, origin='lower', interpolation='nearest')


def _save(fig, path):
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def _lookup(rows, experiment, method, spokes=None):
    return next(r for r in rows if r['experiment'] == experiment and r['method'] == method
                and (spokes is None or r['spokes'] == spokes))


def _score(row):
    return f"NRMSE {row['nrmse']:.3f}, SSIM {row['ssim']:.3f}"


def phantom_maps(phantom, path):
    maps = [('PD', phantom.PD, 'a.u.', 'gray'), ('T1', phantom.T1, 's', 'viridis'),
            ('T2', phantom.T2, 's', 'viridis'), ('B0', phantom.B0, 'Hz', 'RdBu_r')]
    mask = phantom.PD[:, :, 0].numpy() > 0
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.3), layout='constrained')
    for ax, (name, data, unit, cmap) in zip(axes, maps):
        img = np.where(mask, data[:, :, 0].numpy(), np.nan).T
        im = _show(ax, img, np.nanmax(img), cmap)
        if name == 'B0':
            lim = np.nanpercentile(np.abs(img), 99)
            im.set_clim(-lim, lim)
        ax.set_title(f'{name} [{unit}]')
        fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, path)


def trajectory(k_rad, k_cart, p, path):
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6), sharex=True, sharey=True, layout='constrained')
    panels = [(k_cart, 'Cartesian reference')]
    panels += [(k_rad[::r], f'Radial, {p.n_spokes // r} spokes') for r in FACTORS]
    for ax, (k, title) in zip(axes, panels):
        for line in k:
            ax.plot(line[:, 0], line[:, 1], color=BLUE, lw=0.5)
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlabel('kx [1/m]')
    axes[0].set_ylabel('ky [1/m]')
    _save(fig, path)


def sequence_diagram(seq_rad, seq_cart, p, path):
    """One TR of each sequence (gradients and ADC), taken from the .seq waveforms."""
    fig, axes = plt.subplots(4, 2, figsize=(9, 4.2), sharex=True, sharey='row', layout='constrained')
    # Late TRs, so the spoke is oblique and the phase encode is not zero.
    for col, (seq, title, index) in enumerate([
        (seq_cart, 'Cartesian GRE', p.n_dummy + p.n // 4),
        (seq_rad, 'Radial GRE', p.n_dummy + p.n_spokes // 6),
    ]):
        t0 = index * p.tr
        waves, _, _, t_adc, _ = seq.waveforms_and_times(append_RF=True)
        for row, (channel, label, scale) in enumerate([
            (3, 'RF [Hz]', 1), (0, 'Gx [mT/m]', 1e3 / 42.576e6),
            (1, 'Gy [mT/m]', 1e3 / 42.576e6), (2, 'Gz [mT/m]', 1e3 / 42.576e6),
        ]):
            ax = axes[row, col]
            t, w = waves[channel][0].real, waves[channel][1]
            w = np.abs(w) if channel == 3 else w.real
            keep = (t >= t0 - 1e-4) & (t <= t0 + p.tr + 1e-4)
            ax.plot((t[keep] - t0) * 1e3, w[keep] * scale, color=BLUE, lw=1.2)
            adc = (np.asarray(t_adc) - t0) * 1e3
            adc = adc[(adc >= 0) & (adc <= p.tr * 1e3)]
            ax.axvspan(adc.min(), adc.max(), color=ORANGE, alpha=0.25, lw=0,
                       label='ADC' if (row, col) == (0, 1) else None)
            if col == 0:
                ax.set_ylabel(label)
        axes[0, col].set_title(title)
        axes[-1, col].set_xlabel('time within TR [ms]')
        axes[-1, col].set_xlim(0, p.tr * 1e3)
    axes[0, 1].legend(loc='upper right')
    _save(fig, path)


def dcf_profiles(coord, dcfs, path):
    """DCF along one spoke, each scaled to the same total weight."""
    radius = coord.shape[1] // 2
    k = np.arange(coord.shape[1]) - radius
    fig, ax = plt.subplots(figsize=(5, 2.6), layout='constrained')
    for (name, w), color in zip(dcfs.items(), (AQUA, BLUE, ORANGE)):
        ax.plot(k, w[0] / w.mean(), color=color, label=DCF_LABEL[name],
                ls='--' if name == 'pipe-menon' else '-')
    ax.set_xlabel('position along spoke [cycles/FOV]')
    ax.set_ylabel('weight / mean weight')
    ax.grid(axis='y')
    ax.legend(loc='upper center', ncols=3, bbox_to_anchor=(0.5, 1.2))
    _save(fig, path)


def e1_panel(reference, images, rows, path):
    ref = np.abs(reference)
    vmax = ref.max()
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.6), layout='constrained')
    _show(axes[0, 0], ref, vmax)
    axes[0, 0].set_title('Cartesian reference')
    axes[1, 0].axis('off')
    for col, (name, img) in enumerate(images.items(), start=1):
        fitted = metrics.fit(img, ref)
        _show(axes[0, col], fitted, vmax)
        axes[0, col].set_title(f"{DCF_LABEL[name]}\n{_score(_lookup(rows, 'E1', name))}")
        err = _show(axes[1, col], np.abs(fitted - ref) / vmax, ERROR_MAX, 'magma')
    axes[1, 1].set_ylabel('|error|')
    fig.colorbar(err, ax=axes[1, 1:], shrink=0.8, label='|error| / max(reference)', extend='max')
    _save(fig, path)


def e2_panel(reference, images, rows, path):
    ref = np.abs(reference)
    vmax = ref.max()
    spokes = sorted({s for _, s in images}, reverse=True)
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.6), layout='constrained')
    for ax in axes[:, 0]:
        ax.axis('off')
    axes[0, 0].axis('on')
    _show(axes[0, 0], ref, vmax)
    axes[0, 0].set_title('Cartesian reference')
    for col, s in enumerate(spokes, start=1):
        for row, (method, label, key) in enumerate([
            ('gridding', 'Gridding + ramp DCF', 'gridding+ramp'), ('cs', 'Compressed sensing', 'cs')]):
            fitted = metrics.fit(images[method, s], ref)
            _show(axes[2 * row, col], fitted, vmax)
            axes[2 * row, col].set_title(f"{label}, {s} spokes\n{_score(_lookup(rows, 'E2', key, s))}", fontsize=8)
            err = _show(axes[2 * row + 1, col], np.abs(fitted - ref) / vmax, ERROR_MAX, 'magma')
    for row in (1, 3):
        axes[row, 1].set_ylabel('|error|')
    fig.colorbar(err, ax=axes[:, 1:], location='bottom', shrink=0.4, pad=0.01,
                 label='|error| / max(reference)', extend='max')
    _save(fig, path)


def e2_curves(rows, sweep, dcf, path):
    spokes = sorted({r['spokes'] for r in rows if r['experiment'] == 'E2'}, reverse=True)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), layout='constrained')
    x = np.arange(len(spokes))
    for ax, metric, label in ((axes[0], 'nrmse', 'NRMSE'), (axes[1], 'ssim', 'SSIM')):
        for method, name, color, marker in ((f'gridding+{dcf}', 'Gridding + DCF', BLUE, 'o'),
                                            ('least-squares', 'Least squares (λ = 0)', AQUA, '^'),
                                            ('cs', 'CS', ORANGE, 's')):
            ax.plot(x, [_lookup(rows, 'E2', method, s)[metric] for s in spokes],
                    color=color, marker=marker, ms=6, label=name)
        ax.set_xticks(x, [str(s) for s in spokes])
        ax.set_xlabel('spokes')
        ax.set_title(label)
        ax.set_ylim(0, 1 if metric == 'ssim' else None)
        ax.grid(axis='y')
    axes[1].legend(loc='lower left')

    ax = axes[2]
    for s, shade in zip(spokes, ('#9ec5f4', BLUE, '#0d366b')):
        pts = [r for r in sweep if r['spokes'] == s]
        ax.plot([r['lambda_fraction'] for r in pts], [r['nrmse'] for r in pts],
                color=shade, marker='o', ms=5, label=f'{s} spokes')
    ax.set_xscale('log')
    ax.set_xlabel('λ / λmax')
    ax.set_title('CS: NRMSE against λ')
    ax.set_ylim(0, None)
    ax.grid(axis='y')
    ax.legend()
    _save(fig, path)
