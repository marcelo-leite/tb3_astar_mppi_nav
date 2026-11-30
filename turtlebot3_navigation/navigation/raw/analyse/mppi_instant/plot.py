import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Polygon
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import load_session, cells_extent, rollout, plt_style, N_PANELS, ROBOT_RADIUS

plt.rcParams.update(plt_style)

OUT = Path(__file__).parent

flags     = [a for a in sys.argv[1:] if a.startswith('--')]
pos_args  = [a for a in sys.argv[1:] if not a.startswith('--')]
SLIDER    = '--slider' in flags
path_arg  = pos_args[0] if pos_args else None
tick_arg  = int(pos_args[1]) if len(pos_args) > 1 else None
d = load_session(path_arg)

timestamps   = d['timestamps']
robot_poses  = d['robot_poses']
costmap_grid = d['costmap_grid']
costmap_orig = d['costmap_origin']
resolution   = float(d['costmap_resolution'])
if 'global_path_smooth_list' in d:
    path_smooth_list = list(d['global_path_smooth_list'])
    path_replan_ts   = d['global_path_replan_ts']
else:
    path_smooth_list = [d['global_path_smooth']]
    path_replan_ts   = np.array([0.0])
samples_v    = d['samples_v'].astype(np.float64)
samples_w    = d['samples_w'].astype(np.float64)
weights      = d['weights'].astype(np.float64)
costs        = d['costs'].astype(np.float64)
best_v_traj  = d['best_v_traj'].astype(np.float64)
best_w_traj  = d['best_w_traj'].astype(np.float64)

params = d['params'].item() if hasattr(d['params'], 'item') else d['params'][0]
DT           = float(params.get('DT', 0.05))
N_SAMPLES    = int(params.get('N_SAMPLES', 400))
LAMBDA       = float(params.get('LAMBDA', 1.0))

T       = len(timestamps)
T_total = float(timestamps[-1]) if T > 0 else 0.0

VALID = np.flatnonzero([np.isfinite(weights[k]).all() and np.isfinite(samples_v[k]).all()
                        and np.isfinite(samples_w[k]).all() for k in range(T)])


def nearest_valid(k: int) -> int:
    return int(VALID[np.argmin(np.abs(VALID - k))])


ti = tick_arg if tick_arg is not None else T // 2
ti = max(0, min(ti, T - 1))
if ti not in VALID:
    alt = nearest_valid(ti)
    ti = alt

occ_all   = d.get('occupancy_grid')
HAS_OCC   = (occ_all is not None and getattr(occ_all, 'ndim', 0) == 3)
cmap_traj = plt.get_cmap('viridis_r')
norm_traj = mcolors.LogNorm(vmin=1, vmax=weights.shape[1])
ALPHA_MIN, ALPHA_MAX = 0.12, 1.0
cmap_cost = mcolors.LinearSegmentedColormap.from_list(
    'costmap', ['#f4f6f8', '#d5dade', '#a9b1b8', '#767e86', '#414950'])
norm_cost = mcolors.Normalize(vmin=0, vmax=100)
COST_MAX  = 100.0
OBST_COLOR = '#1c2124'
EPS_SAFE   = False
EPS_STRIDE = 2
SPAN       = None
PANEL_ZOOM = 0.3
REF_COLOR  = 'limegreen'
REF_EDGE   = '#0b3d10'
REF_Z      = 20
TRAJ_COLOR = 'deepskyblue'
TRAJ_EDGE  = '#0d2b36'


SETA = np.array([[1.0, 0.0], [-0.62, 0.72], [-0.30, 0.0], [-0.62, -0.72]])


class HandlerSeta(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        s = height * 0.62
        verts = (SETA - [0.19, 0.0]) * s + (width / 2 - xdescent, height / 2 - ydescent)
        p = Polygon(verts, closed=True, facecolor=orig_handle.get_facecolor(),
                    edgecolor=orig_handle.get_edgecolor(),
                    linewidth=orig_handle.get_linewidth())
        p.set_transform(trans)
        return [p]


def robot_shape(rx: float, ry: float, rth: float) -> np.ndarray:
    c, s = np.cos(rth), np.sin(rth)
    return SETA * ROBOT_RADIUS @ np.array([[c, s], [-s, c]]) + (rx, ry)


def rank_style(posto: np.ndarray) -> np.ndarray:
    cores = cmap_traj(norm_traj(posto))
    if not EPS_SAFE:
        u = np.log(posto) / np.log(max(posto.max(), 2))
        cores[:, 3] = ALPHA_MAX - (ALPHA_MAX - ALPHA_MIN) * u
    return cores


def get_active_path(t: float) -> np.ndarray:
    active_idx = 0
    for k, ts in enumerate(path_replan_ts):
        if ts <= t:
            active_idx = k
    return path_smooth_list[active_idx]


def instant(k: int) -> dict:
    rx, ry, rth = robot_poses[k]
    sv, sw = samples_v[k], samples_w[k]
    bv, bw = best_v_traj[k], best_w_traj[k]
    return {
        'rx': rx, 'ry': ry, 'rth': rth,
        'w': weights[k], 'c': costs[k],
        'traj_xy': rollout(rx, ry, rth, sv, sw, DT),
        'opt_xy': rollout(rx, ry, rth, bv[np.newaxis, :], bw[np.newaxis, :], DT)[0],
        'path_smooth': get_active_path(float(timestamps[k])),
        'reach': float(np.max(np.abs(sv))) * DT * sv.shape[1] if sv.size else 1.0,
    }


def view_limits(st: dict) -> tuple:
    rx, ry = st['rx'], st['ry']
    traj_xy, path_smooth = st['traj_xy'], st['path_smooth']

    near_path = path_smooth
    if path_smooth.shape[0] > 1:
        d_path = np.hypot(path_smooth[:, 0] - rx, path_smooth[:, 1] - ry)
        keep = d_path <= max(st['reach'] * 1.2, 0.5)
        if np.any(keep):
            near_path = path_smooth[keep]

    xs = np.concatenate([traj_xy[..., 0].ravel(), near_path[:, 0], [rx]])
    ys = np.concatenate([traj_xy[..., 1].ravel(), near_path[:, 1], [ry]])
    mx = 0.08 * max(xs.max() - xs.min(), 1e-6)
    my = 0.08 * max(ys.max() - ys.min(), 1e-6)
    xlim = (xs.min() - mx, xs.max() + mx)
    ylim = (ys.min() - my, ys.max() + my)

    if SPAN:
        xlim = (rx - SPAN / 2, rx + SPAN / 2)
        ylim = (ry - SPAN / 2, ry + SPAN / 2)
    return xlim, ylim


def draw_state(ax, k: int, legend: bool = True, show_tick: bool = False,
               fast: bool = False) -> None:
    st = instant(k)
    rx, ry, rth = st['rx'], st['ry'], st['rth']
    w, traj_xy, opt_xy = st['w'], st['traj_xy'], st['opt_xy']
    path_smooth = st['path_smooth']
    orig = costmap_orig[k]
    has_occ = HAS_OCC and k < occ_all.shape[0]

    xlim, ylim = view_limits(st)

    cg = costmap_grid[k].astype(np.float32)
    og = occ_all[k] if has_occ else None

    r0 = c0 = 0
    r1, c1 = cg.shape
    if fast:
        r0 = max(int((ylim[0] - orig[1]) / resolution) - 2, 0)
        r1 = min(int((ylim[1] - orig[1]) / resolution) + 3, cg.shape[0])
        c0 = max(int((xlim[0] - orig[0]) / resolution) - 2, 0)
        c1 = min(int((xlim[1] - orig[0]) / resolution) + 3, cg.shape[1])

    if r1 > r0 and c1 > c0:
        cg_v = cg[r0:r1, c0:c1]
        rgb = np.ones((*cg_v.shape, 3), dtype=np.float64)
        inflated = cg_v > 0
        rgb[inflated] = cmap_cost(norm_cost(cg_v[inflated]))[:, :3]
        if og is not None:
            rgb[og[r0:r1, c0:c1] >= 50] = mcolors.to_rgb(OBST_COLOR)
        ax.imshow(rgb, origin='lower',
                  extent=cells_extent(cg_v.shape[0], cg_v.shape[1], resolution,
                                      (orig[0] + c0 * resolution,
                                       orig[1] + r0 * resolution)),
                  aspect='equal', interpolation='nearest', zorder=1)

    ax.add_patch(Polygon(robot_shape(rx, ry, rth), closed=True, facecolor='crimson',
                         edgecolor='k', linewidth=0.6, zorder=REF_Z + 1, label='Robô'))

    if path_smooth.shape[0] > 1:
        ax.plot(path_smooth[:, 0], path_smooth[:, 1],
                '--', color=REF_COLOR, linewidth=1.6, zorder=REF_Z,
                path_effects=[pe.Stroke(linewidth=3.4, foreground=REF_EDGE), pe.Normal()],
                label='Caminho de referência')

    order = np.argsort(w)[::-1]
    cores = rank_style(np.arange(1, order.size + 1))
    order, cores = order[::-1], cores[::-1]
    lw = 0.3 if EPS_SAFE else 0.85
    if EPS_SAFE:
        order, cores = order[::EPS_STRIDE], cores[::EPS_STRIDE]
    if fast:
        ax.add_collection(LineCollection([traj_xy[i] for i in order], colors=cores,
                                         linewidths=lw, zorder=4,
                                         capstyle='projecting', joinstyle='round'))
    else:
        for i, cor in zip(order, cores):
            ax.plot(traj_xy[i, :, 0], traj_xy[i, :, 1], '-',
                    color=cor, linewidth=lw, zorder=4)

    ax.plot(opt_xy[:, 0], opt_xy[:, 1], '-', color=TRAJ_COLOR, linewidth=1.8,
            zorder=7, path_effects=[pe.Stroke(linewidth=3.6, foreground=TRAJ_EDGE),
                                    pe.Normal()])


    tick_txt = f'   (tick {k}/{T - 1})' if show_tick else ''
    ax.set_title(f'Amostras MPPI  —  t = {timestamps[k]:.1f} s / {T_total:.1f} s'
                 f'{tick_txt}', fontsize=10)
    ax.set_xlabel('x [m]', fontsize=8)
    ax.set_ylabel('y [m]', fontsize=8)
    ax.set_aspect('equal')

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    if legend:
        handles, _ = ax.get_legend_handles_labels()
        handles.append(Line2D([0], [0], color=TRAJ_COLOR, linewidth=1.8,
                              path_effects=[pe.Stroke(linewidth=3.6, foreground=TRAJ_EDGE),
                                            pe.Normal()],
                              label='Trajetória escolhida'))
        handles.append(Patch(facecolor=OBST_COLOR if has_occ
                             else cmap_cost(norm_cost(COST_MAX)),
                             label='Obstáculo'))
        handles.append(Patch(facecolor=cmap_cost(norm_cost(35.0)),
                             edgecolor='#9aa1a8', linewidth=0.4,
                             label='Inflação'))
        ax.legend(handles=handles, fontsize=7,
                  loc='upper right' if fast else 'best',
                  handler_map={Polygon: HandlerSeta()})
    ax.grid(True, linewidth=0.25, alpha=0.5)


def draw_costs(ax, k: int) -> None:
    c = costs[k]
    beta = float(np.min(c))
    ax.hist(c, bins=40, color='steelblue', edgecolor='none', alpha=0.85)
    ax.axvline(beta, color='crimson', linewidth=1.5, linestyle='--',
               label=f'mín = {beta:.1f}')
    ax.set_xlabel('Custo', fontsize=9)
    ax.set_ylabel('Contagem', fontsize=9)
    ax.set_title('Distribuição de custos', fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, linewidth=0.25, alpha=0.5, axis='y')


def draw_weights(ax, k: int) -> None:
    w = weights[k]
    uniform = 1.0 / N_SAMPLES
    ax.hist(w, bins=40, color='darkorange', edgecolor='none', alpha=0.85)
    ax.axvline(uniform, color='navy', linewidth=1.5, linestyle='--',
               label=f'Uniforme 1/N = {uniform:.4f}')
    ax.set_yscale('log')
    ax.set_xlabel('Peso', fontsize=9)
    ax.set_ylabel('Contagem (log)', fontsize=9)
    ax.set_title('Distribuição de pesos', fontsize=10)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, linewidth=0.25, alpha=0.5, axis='y')


def rank_ticks(n: int) -> list:
    t = [1, 10, 100, 1000, 10000]
    return [v for v in t if v <= n] + ([n] if n not in t else [])


def add_colorbar(fig, ax, k: int):
    n = weights.shape[1]
    sm = plt.cm.ScalarMappable(cmap=cmap_traj, norm=norm_traj)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(f'Posto no ranking de peso  (1ª = mais pesada, {n}ª = menos pesada)',
                   fontsize=8)
    ticks = rank_ticks(n)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f'{v}ª' for v in ticks])
    cbar.ax.invert_yaxis()
    return sm, cbar


def save_all(fig, out_file, exts=('.png', '.pdf', '.eps')) -> None:
    for ext in exts:
        fig.savefig(out_file.with_suffix(ext), bbox_inches='tight', dpi=150,
                    facecolor='white')
    print(f'Saved: {out_file}{" / ".join(exts)}')


def save_figures(k: int) -> None:
    global EPS_SAFE
    for exts, eps_safe in ((('.png', '.pdf'), False), (('.eps',), True)):
        EPS_SAFE = eps_safe
        fig, ax = plt.subplots(figsize=(8, 6.5))
        draw_state(ax, k)
        add_colorbar(fig, ax, k)
        fig.tight_layout()
        save_all(fig, OUT / 'mppi_instant', exts)
        plt.close(fig)
    EPS_SAFE = False

    for name, drawer, size in (('mppi_custos', draw_costs, (5.5, 4.2)),
                               ('mppi_pesos', draw_weights, (5.5, 4.2))):
        fig, ax = plt.subplots(figsize=size)
        drawer(ax, k)
        fig.tight_layout()
        save_all(fig, OUT / name)
        plt.close(fig)


def save_panels() -> None:
    global EPS_SAFE, SPAN
    ticks = [nearest_valid(int(k)) for k in np.linspace(0, T - 1, N_PANELS)]

    SPAN = None
    spans = []
    for k in ticks:
        st = instant(k)
        xl, yl = view_limits(st)
        spans.append(2.0 * max(xl[1] - st['rx'], st['rx'] - xl[0],
                               yl[1] - st['ry'], st['ry'] - yl[0]))
    SPAN = float(max(spans)) * PANEL_ZOOM
    for exts, eps_safe in ((('.png', '.pdf'), False), (('.eps',), True)):
        EPS_SAFE = eps_safe
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        for ax, k in zip(axes.flatten(), ticks):
            draw_state(ax, k, legend=False, fast=True)
            ax.set_title(f't = {timestamps[k]:.1f} s / {T_total:.1f} s', fontsize=10)
            ax.tick_params(labelsize=7)
            ax.set_xlabel('x [m]', fontsize=7)
            ax.set_ylabel('y [m]', fontsize=7)

        sm = plt.cm.ScalarMappable(cmap=cmap_traj, norm=norm_traj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02)
        cbar.set_label(f'Posto no ranking de peso  (1ª = mais pesada, '
                       f'{weights.shape[1]}ª = menos pesada)', fontsize=8)
        postos = rank_ticks(weights.shape[1])
        cbar.set_ticks(postos)
        cbar.set_ticklabels([f'{v}ª' for v in postos])
        cbar.ax.invert_yaxis()
        cbar.ax.tick_params(labelsize=7)

        handles = [
            Line2D([0], [0], color=REF_COLOR, linestyle='--', linewidth=1.6,
                   path_effects=[pe.Stroke(linewidth=3.4, foreground=REF_EDGE), pe.Normal()],
                   label='Caminho de referência'),
            Line2D([0], [0], color=TRAJ_COLOR, linewidth=1.8,
                   path_effects=[pe.Stroke(linewidth=3.6, foreground=TRAJ_EDGE),
                                 pe.Normal()], label='Trajetória escolhida'),
            Polygon(SETA, closed=True, facecolor='crimson', edgecolor='k',
                    linewidth=0.6, label=f'Robô (r = {ROBOT_RADIUS:.3f} m)'),
            Patch(facecolor=OBST_COLOR if HAS_OCC else cmap_cost(norm_cost(COST_MAX)),
                  label='Obstáculo'),
            Patch(facecolor=cmap_cost(norm_cost(35.0)), edgecolor='#9aa1a8',
                  linewidth=0.4, label='Inflação'),
        ]
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        y0 = min(ax.get_tightbbox(rend).transformed(fig.transFigure.inverted()).y0
                 for ax in axes.flatten())
        fig.legend(handles=handles, loc='upper center', ncol=5, fontsize=9,
                   bbox_to_anchor=(0.5, y0), handler_map={Polygon: HandlerSeta()})
        save_all(fig, OUT / 'mppi_instantes', exts)
        plt.close(fig)
    EPS_SAFE = False
    SPAN = None


def run_slider(k0: int) -> None:
    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1], height_ratios=[1, 1],
                          left=0.05, right=0.97, top=0.94, bottom=0.14,
                          wspace=0.28, hspace=0.42)
    ax_state = fig.add_subplot(gs[:, 0])
    ax_cost  = fig.add_subplot(gs[0, 1])
    ax_wt    = fig.add_subplot(gs[1, 1])
    sm, cbar = add_colorbar(fig, ax_state, k0)

    ax_slider = fig.add_axes([0.08, 0.045, 0.62, 0.03])
    slider = Slider(ax_slider, 'tick', int(VALID[0]), int(VALID[-1]),
                    valinit=k0, valstep=1)
    txt = fig.text(0.74, 0.05, '', fontsize=9, va='center')

    state = {'k': k0}

    def redraw(k):
        k = nearest_valid(int(max(0, min(k, T - 1))))
        state['k'] = k
        ax_state.clear()
        draw_state(ax_state, k, show_tick=True, fast=True)
        for a, drawer in ((ax_cost, draw_costs), (ax_wt, draw_weights)):
            a.clear()
            drawer(a, k)
        txt.set_text(f't = {timestamps[k]:.1f} s   |   ←/→ passo    home/end extremos')
        fig.canvas.draw_idle()

    def on_slider(val):
        if int(val) != state['k']:
            redraw(int(val))

    def on_key(event):
        step = {'left': -1, 'right': 1, 'pagedown': -10, 'pageup': 10}.get(event.key)
        if step is not None:
            slider.set_val(nearest_valid(state['k'] + step))
        elif event.key == 'home':
            slider.set_val(int(VALID[0]))
        elif event.key == 'end':
            slider.set_val(int(VALID[-1]))

    slider.on_changed(on_slider)
    fig.canvas.mpl_connect('key_press_event', on_key)
    redraw(k0)
    plt.show()


save_panels()

