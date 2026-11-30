import sys
import warnings
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import collections

OUT = Path(__file__).parent
V_MAX = 0.22
SUCCESS = 'reached'
SMOOTH = 5
ROBOT_RADIUS = 0.1

COLS = [
    ('t_f',   't_f [s]',     r'$t_f$ [s]',      '{:.1f}'),
    ('L',     'L [m]',       r'$L$ [m]',        '{:.2f}'),
    ('v',     'v_med [m/s]', r'$\bar v$ [m/s]', '{:.3f}'),
    ('d_min', 'd_o_min [m]', r'$d_{o,\min}$ [m]', '{:.3f}'),
    ('d_med', 'd_o_med [m]', r'$\bar d_{o}$ [m]',  '{:.3f}'),
]


def scan_clearance(scan, meta):
    rmin, rmax = (float(v) for v in meta[2:4])
    R = scan.shape[1]
    r = np.where(np.isfinite(scan) & (scan >= rmin) & (scan <= rmax), scan, np.nan)

    idx = (np.arange(R)[:, None] + np.arange(SMOOTH) - SMOOTH // 2) % R
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmin(np.nanmedian(r[:, idx], axis=2), axis=1)


def mean_speed(cdir, fallback):
    f = cdir / 'highrate.npz'
    if not f.is_file():
        return fallback, 'L/t_f'
    tw = np.load(f, allow_pickle=True)['twist_odom']
    if tw.size == 0:
        return fallback, 'L/t_f'
    return float(np.abs(tw[:, 0]).mean()), 'odom'


def measure(cdir):
    d = dict(np.load(cdir / 'session.npz', allow_pickle=True))
    t = d['timestamps'].astype(np.float64)
    poses = d['robot_poses'].astype(np.float64)
    p = poses[np.isfinite(poses).all(axis=1)]
    assert len(p) > 1, f'{cdir.name}: menos de duas poses validas'

    goal = d['goal_pose'].astype(np.float64)
    outcome = str(d['outcome']) if 'outcome' in d else 'unknown'

    t_f = float(t[-1])
    L = float(np.hypot(*np.diff(p[:, :2], axis=0).T).sum())
    d0 = float(np.hypot(*(goal[:2] - p[0, :2])))
    v, v_src = mean_speed(cdir, L / t_f if t_f > 0 else np.nan)


    scan = d['scan_ranges'].astype(np.float64)
    clr = scan_clearance(scan, d['scan_meta']) - ROBOT_RADIUS

    return {
        'coleta': cdir.name,
        'desfecho': outcome,
        'ok': outcome == SUCCESS,
        't_f': t_f,
        'L': L,
        'v': v,
        'd_min': float(np.nanmin(clr)),
        'd_med': float(np.nanmean(clr)),
        'd0': d0,
        'v_src': v_src,
    }


def label(row):
    if row['ok']:
        return 'sucesso'
    if row['desfecho'] == 'unknown':
        return 'desconhecido'
    return f'falha ({row["desfecho"]})'


def stats(rows):
    ok = [r for r in rows if r['ok']]
    base = ok if ok else rows
    media, faixa = {}, {}
    for c, _, _, f in COLS:
        v = np.array([float(f.format(r[c])) for r in base], dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            media[c] = faixa[c] = None
            continue
        media[c] = (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0)
        faixa[c] = (float(np.median(v)), float(v.min()), float(v.max()))
    return ok, base, media, faixa


def num(txt):
    return txt.replace('.', '{,}')


path_arg = sys.argv[1] if len(sys.argv) > 1 else None
cdirs = collections(path_arg)
batch = cdirs[0].parent
print(f'Lote: {batch}  ({len(cdirs)} coletas)')

rows = [measure(c) for c in cdirs]
ok, base, media, faixa = stats(rows)

taxa = f'{len(ok)}/{len(rows)} ({100.0 * len(ok) / len(rows):.0f} %)'
head = ['Coleta', 'Desfecho'] + [n for _, n, _, _ in COLS]
body = [[r['coleta'], label(r)] + [f.format(r[c]) for c, _, _, f in COLS] for r in rows]
foot = [
    ['Media±DP', taxa] +
    [(f.format(media[c][0]) + '±' + f.format(media[c][1])) if media[c] else '—'
     for c, _, _, f in COLS],
    ['Mediana', ''] +
    [f.format(faixa[c][0]) if faixa[c] else '—' for c, _, _, f in COLS],
    ['[min–max]', ''] +
    [(f'[{f.format(faixa[c][1])}–{f.format(faixa[c][2])}]') if faixa[c] else '—'
     for c, _, _, f in COLS],
]

width = [max(len(row[i]) for row in [head] + body + foot) for i in range(len(head))]


def render(row):
    return '  '.join([row[0].ljust(width[0]), row[1].ljust(width[1])] +
                     [row[i].rjust(width[i]) for i in range(2, len(row))])


rule = '-' * len(render(head))
print()
print(render(head))
print(rule)
for row in body:
    print(render(row))
print(rule)
for row in foot:
    print(render(row))
print()

caption = (
    r'Resultados por coleta'
)

tex = [
    r'\begin{table}[htbp]',
    r'\centering',
    r'\caption{' + caption + '}',
    r'\label{tab:' + batch.name.replace('_', '-') + '}',
    r'\footnotesize',
    r'\setlength{\tabcolsep}{4pt}',
    r'\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%',
    r'\begin{tabular}{ll' + 'r' * len(COLS) + '}',
    r'\toprule',
    ' & '.join(['Coleta', 'Desfecho'] + [t for _, _, t, _ in COLS]) + r' \\',
    r'\midrule',
]
tex += [' & '.join([r['coleta'], label(r)] +
                   [num(f.format(r[c])) for c, _, _, f in COLS]) + r' \\'
        for r in rows]
tex += [
    r'\midrule',
    ' & '.join([r"M\'edia $\pm$ DP", taxa.replace('%', r'\%')] +
               [(f'${num(f.format(media[c][0]))} \\pm {num(f.format(media[c][1]))}$'
                 if media[c] else '--') for c, _, _, f in COLS]) + r' \\',
    ' & '.join(['Mediana', ''] +
               [(f'${num(f.format(faixa[c][0]))}$' if faixa[c] else '--')
                for c, _, _, f in COLS]) + r' \\',
    ' & '.join([r"M\'in--m\'ax", ''] +
               [(f'{num(f.format(faixa[c][1]))}--{num(f.format(faixa[c][2]))}'
                 if faixa[c] else '--') for c, _, _, f in COLS]) + r' \\',
    r'\bottomrule',
    r'\end{tabular}}',
    r'\end{table}',
]

out_tex = OUT / f'tabela_{batch.name}.tex'
out_tex.write_text('\n'.join(tex) + '\n', encoding='utf-8')
print(f'Saved: {out_tex}')

pior = min((r for r in rows if np.isfinite(r['d_min'])),
           key=lambda r: r['d_min'], default=None)
if pior is not None:
    print(f'Pior folga do lote: {pior["d_min"]:.3f} m do sensor em {pior["coleta"]}')
