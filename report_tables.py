"""Write the report's result tables (report/tables/*.tex) from results/*/metrics.csv."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = {
    'none': 'No DCF', 'ramp': 'Ramp', 'pipe-menon': 'Pipe--Menon',
    'gridding+ramp': 'Gridding + ramp', 'gridding+pipe-menon': 'Gridding + Pipe--Menon',
    'least-squares': r'Least squares ($\lambda=0$)', 'cs': 'CS',
    'reference, k disc': r'Reference limited to the $k$-space disc',
}


def load(name):
    with open(ROOT / 'results' / name / 'metrics.csv', newline='') as f:
        return list(csv.DictReader(f))


def cells(row):
    return ' & '.join(f'{float(row[k]):.3f}' for k in ('nrmse', 'ssim', 'nrmse_brain', 'ssim_brain'))


def lam(row):
    """All swept values are powers of ten."""
    return f"$10^{{{round(math.log10(float(row['lambda_fraction'])))}}}$" if row['method'] == 'cs' else '--'


def e1_table(rows):
    out = [f"{NAMES[r['method']]} & {cells(r)} \\\\" for r in rows if r['experiment'] == 'E1']
    out += [r'\midrule'] + [f"{NAMES[r['method']]} & {cells(r)} \\\\" for r in rows if r['experiment'] == 'floor']
    return out


def e2_table(rows):
    out, last = [], None
    for r in (r for r in rows if r['experiment'] == 'E2'):
        if last not in (None, r['spokes']):
            out.append(r'\midrule')
        label = r['spokes'] if r['spokes'] != last else ''
        out.append(f"{label} & {NAMES[r['method']]} & {lam(r)} & {cells(r)} \\\\")
        last = r['spokes']
    return out


def main():
    out = ROOT / 'report' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    for name in ('64', '128', '64_dummies20'):
        rows = load(name)
        (out / f'e1_{name}.tex').write_text('\n'.join(e1_table(rows)) + '\n')
        (out / f'e2_{name}.tex').write_text('\n'.join(e2_table(rows)) + '\n')


if __name__ == '__main__':
    main()
