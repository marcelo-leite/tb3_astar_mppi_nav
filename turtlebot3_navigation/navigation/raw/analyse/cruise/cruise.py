import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import collections

TOL_REL = 0.10


def v_ref(cdir: Path, override: float | None) -> float:
    if override is not None:
        return override
    params = np.load(cdir / 'session.npz', allow_pickle=True)['params'].item()
    return float(params['v_des'])


def band(t: np.ndarray, v: np.ndarray, ref: float, tol: float) -> dict:
    dt = np.clip(np.diff(t, append=t[-1]), 0.0, None)
    inside = np.abs(v - ref) <= tol
    below  = v < ref - tol
    above  = v > ref + tol

    return {
        'tempo':  100.0 * dt[inside].sum() / dt.sum(),
        'abaixo': 100.0 * dt[below].sum() / dt.sum(),
        'acima':  100.0 * dt[above].sum() / dt.sum(),
    }


path_arg = sys.argv[1] if len(sys.argv) > 1 else None
ref_arg  = float(sys.argv[2]) if len(sys.argv) > 2 else None
cdirs = collections(path_arg)

rows = []
for cdir in cdirs:
    ref = v_ref(cdir, ref_arg)
    tol = TOL_REL * ref
    hr = dict(np.load(cdir / 'highrate.npz', allow_pickle=True))
    t = np.asarray(hr['cmd_fast_ts'], dtype=np.float64)
    v = np.asarray(hr['cmd_fast'][:, 0], dtype=np.float64)
    if t.size < 2:
        continue
    rows.append({'coleta': cdir.name, 'ref': ref, 'tol': tol, **band(t, v, ref, tol)})

print(f'Lote: {cdirs[0].parent}  ({len(cdirs)} coletas)')

head = f'{"coleta":8s} {"tempo na faixa":>15s} {"abaixo":>8s} {"acima":>7s}'
print(head)
print('-' * len(head))
for r in rows:
    print(f'{r["coleta"]:8s} {r["tempo"]:14.1f}% {r["abaixo"]:7.1f}% {r["acima"]:6.1f}%')

if len(rows) > 1:
    print('-' * len(head))
    m = {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows]))
         for k in ('tempo', 'abaixo', 'acima')}
    print(f'{"média":8s} {m["tempo"][0]:8.1f} +- {m["tempo"][1]:3.1f}% '
          f'{m["abaixo"][0]:7.1f}% {m["acima"][0]:6.1f}%')
