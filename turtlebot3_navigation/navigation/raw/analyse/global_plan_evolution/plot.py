import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import load_session, cells_extent, N_PANELS, plt_style, ROBOT_RADIUS

plt.rcParams.update(plt_style)

OUT = Path(__file__).parent

path_arg = sys.argv[1] if len(sys.argv) > 1 else None
d = load_session(path_arg)

timestamps    = d['timestamps']
robot_poses   = d['robot_poses']
costmap_grid  = d['costmap_grid']
costmap_origin= d['costmap_origin']
resolution    = float(d['costmap_resolution'])
goal_pose     = d['goal_pose']

if 'global_path_smooth_list' in d:
    path_smooth_list = list(d['global_path_smooth_list'])
    path_replan_ts   = d['global_path_replan_ts']
else:
    path_smooth_list = [d['global_path_smooth']]
    path_replan_ts   = np.array([0.0])

T        = len(timestamps)
T_total  = float(timestamps[-1]) if T > 0 else 0.0

def get_active_path(t: float) -> np.ndarray:
    active_idx = 0
    for k, ts in enumerate(path_replan_ts):
        if ts <= t:
            active_idx = k
    return path_smooth_list[active_idx]

t_idx = np.linspace(0, T - 1, N_PANELS, dtype=int)

extents = [cells_extent(costmap_grid[ti].shape[0], costmap_grid[ti].shape[1],
                        resolution, costmap_origin[ti][:2]) for ti in t_idx]
XLIM = (min(e[0] for e in extents), max(e[1] for e in extents))
YLIM = (min(e[2] for e in extents), max(e[3] for e in extents))

fig, axes = plt.subplots(2, 3, figsize=(10, 8))
axes = axes.flatten()

for panel, ti in enumerate(t_idx):
    ax = axes[panel]

    cmap = costmap_grid[ti]
    orig = costmap_origin[ti]
    ext  = cells_extent(cmap.shape[0], cmap.shape[1], resolution, orig[:2])

    ax.imshow(cmap, origin='lower', extent=ext,
              cmap='gray_r', vmin=-1, vmax=100, alpha=0.75, aspect='equal')

    path_smooth = get_active_path(float(timestamps[ti]))
    if path_smooth.shape[0] > 1:
        ax.plot(path_smooth[:, 0], path_smooth[:, 1],
                '-', color='limegreen', linewidth=1.6, label='Caminho suavizado', zorder=3)
        ax.scatter(*path_smooth[0],  color='limegreen', s=8, zorder=3)

    trail = robot_poses[:ti + 1, :2]
    if len(trail) > 1:
        for i in range(len(trail) - 1):
            alpha = 0.25 + 0.75 * i / max(len(trail) - 2, 1)
            ax.plot(trail[i:i+2, 0], trail[i:i+2, 1],
                    '-', color='royalblue', alpha=alpha, linewidth=1.5, zorder=4)
    elif len(trail) == 1:
        ax.scatter(*trail[0], color='royalblue', s=20, zorder=4)

    rx, ry = robot_poses[ti][:2]
    ax.add_patch(mpatches.Circle((rx, ry), ROBOT_RADIUS, facecolor='crimson',
                                 edgecolor='k', linewidth=0.5, alpha=0.9, zorder=6))

    ax.scatter(goal_pose[0], goal_pose[1], marker='x', s=130,
               color='darkorange', linewidths=2.4, zorder=7)

    ax.set_title(f't = {timestamps[ti]:.1f} s / {T_total:.1f} s', fontsize=9)
    ax.set_xlabel('x [m]', fontsize=7)
    ax.set_ylabel('y [m]', fontsize=7)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect('equal')
    ax.grid(True, linewidth=0.25, alpha=0.5)
    ax.tick_params(labelsize=7)

handles = [
    mpatches.Patch(color='limegreen', label='Trajetória de referência'),
    mpatches.Patch(color='royalblue', label='Trajetória percorrida'),
    mpatches.Patch(color='crimson',   label='Posição do robô'),
    Line2D([], [], linestyle='none', marker='x', markersize=9,
           color='darkorange', markeredgewidth=2.4),
]
labels = ['Trajetória de referência', 'Trajetória percorrida',
          f'Robô (r = {ROBOT_RADIUS:.3f} m)', 'Objetivo']
fig.legend(handles=handles, labels=labels, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.02))

n_replans = len(path_smooth_list)
plt.tight_layout()

out_file = OUT / 'evolucao_caminho_global'
plt.savefig(out_file.with_suffix('.png'), bbox_inches='tight', dpi=150)
plt.savefig(out_file.with_suffix('.eps'), bbox_inches='tight')

print(f'Saved: {out_file}.png / .eps')
plt.show()
