import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import load_session, load_highrate, plt_style

plt.rcParams.update(plt_style)

OUT = Path(__file__).parent

path_arg = sys.argv[1] if len(sys.argv) > 1 else None
d = load_session(path_arg)

params     = d['params'].item() if hasattr(d['params'], 'item') else d['params'][0]
MAX_V      = float(params.get('MAX_V', 0.22))
MIN_V      = float(params.get('MIN_V', -0.1))
MAX_W      = float(params.get('MAX_W', 2.84))
V_DES      = params.get('v_des')

hr = load_highrate(path_arg)

t = np.asarray(hr['cmd_fast_ts'], dtype=np.float64)
v = np.asarray(hr['cmd_fast'][:, 0], dtype=np.float64)
w = np.asarray(hr['cmd_fast'][:, 1], dtype=np.float64)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    out_file = OUT / name
    for ext in ('.png', '.pdf', '.eps'):
        fig.savefig(out_file.with_suffix(ext), bbox_inches='tight',
                    dpi=150 if ext == '.png' else 600, facecolor='white')
    print(f'Saved: {out_file}.png / .pdf / .eps')


fig_v, ax_v = plt.subplots(figsize=(11, 3.5))
fig_w, ax_w = plt.subplots(figsize=(11, 3.5))

ax_v.plot(t, v, '-', color='steelblue', linewidth=1.2,
          label='saída do MPPI')
ax_v.axhline(MAX_V, color='crimson', linestyle='--', linewidth=1.0,
             label=f'limites  [{MIN_V:g}, {MAX_V:g}] m/s')
ax_v.axhline(MIN_V, color='crimson', linestyle='--', linewidth=1.0)
if V_DES is not None:
    ax_v.axhline(float(V_DES), color='seagreen', linestyle=':', linewidth=1.4,
                 label=f'cruzeiro  {float(V_DES):g} m/s')
ax_v.axhline(0.0, color='gray', linewidth=0.6)
ax_v.set_xlabel('t [s]', fontsize=9)
ax_v.set_ylabel('v [m/s]', fontsize=9)
ax_v.set_ylim(MIN_V - 0.03, 0.25)
ax_v.set_yticks(np.sort(np.append(np.arange(np.ceil(MIN_V / 0.05) * 0.05, 0.25 + 1e-9, 0.05), MAX_V)))
ax_v.set_xlim(t[0], t[-1])
ax_v.legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)

ax_w.plot(t, w, '-', color='darkorange', linewidth=1.2,
          label='saída do MPPI')
ax_w.axhline(MAX_W, color='crimson', linestyle='--', linewidth=1.0,
             label=f'limites  ±{MAX_W:g} rad/s')
ax_w.axhline(-MAX_W, color='crimson', linestyle='--', linewidth=1.0)
ax_w.axhline(0.0, color='gray', linewidth=0.6)
ax_w.set_xlabel('t [s]', fontsize=9)
ax_w.set_ylabel('ω [rad/s]', fontsize=9)
ax_w.set_xlim(t[0], t[-1])
ax_w.legend(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

for ax in (ax_v, ax_w):
    ax.grid(True, linewidth=0.25, alpha=0.5)
    ax.tick_params(labelsize=8)

_save(fig_v, 'mppi_cmd_linear')
_save(fig_w, 'mppi_cmd_angular')
plt.show()
