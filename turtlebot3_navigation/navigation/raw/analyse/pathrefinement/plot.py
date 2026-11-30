import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import load_session, cells_extent, plt_style

from turtlebot3_navigation.navigation.tools.rdp import rdp

plt.rcParams.update(plt_style)

OUT = Path(__file__).parent

EPSILON = 0.05
MARGIN = 0.25
ZOOM_ARC = 0.10
ZOOM_PAD = 0.10
ZOOM_MIN = 0.5
CELL_GRID_MAX = 0.60

CMAP_COST = mcolors.LinearSegmentedColormap.from_list(
    'costmap', ['#f4f6f8', '#d5dade', '#a9b1b8', '#767e86', '#414950'])
NORM_COST = mcolors.Normalize(vmin=0, vmax=100)
OBST_COLOR = '#1c2124'

SESSION_PATH = None

K = 60
AT = 0.7 # maze
# K = 20
# AT = 0.281 #house
BEST = False

d = load_session(SESSION_PATH)

costmap_grid   = d['costmap_grid']
costmap_origin = d['costmap_origin']
resolution     = float(d['costmap_resolution'])
goal_pose      = d['goal_pose']
raw_list       = list(d['global_path_raw_list'])
raw_ts         = d['global_path_raw_ts']

def max_turn(pts):
    if len(pts) < 3:
        return 0.0
    seg = np.diff(pts, axis=0)
    n = np.linalg.norm(seg, axis=1)
    ok = n > 1e-9
    seg, n = seg[ok], n[ok]
    if len(seg) < 2:
        return 0.0
    cos = (seg[:-1] * seg[1:]).sum(axis=1) / (n[:-1] * n[1:])
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max())


if BEST:
    scores = [max_turn(rdp(np.asarray(r, dtype=float), EPSILON))
              if np.asarray(r).shape[0] > 2 else 0.0 for r in raw_list]
    K = int(np.argmax(scores))

assert 0 <= K < len(raw_list), f'Indice de replanejamento fora de [0, {len(raw_list) - 1}]'

raw = np.asarray(raw_list[K], dtype=float)

pruned = rdp(raw, EPSILON)

ti   = int(np.argmin(np.abs(d['timestamps'] - raw_ts[K])))
cmap = costmap_grid[ti]
orig = costmap_origin[ti]
ext  = cells_extent(cmap.shape[0], cmap.shape[1], resolution, orig[:2])

occ_all = d.get('occupancy_grid')
HAS_OCC = occ_all is not None and getattr(occ_all, 'ndim', 0) == 3
rgb = np.ones((*cmap.shape, 3), dtype=np.float64)
inflado = cmap > 0
rgb[inflado] = CMAP_COST(NORM_COST(cmap[inflado]))[:, :3]
if HAS_OCC:
    rgb[occ_all[ti] >= 50] = mcolors.to_rgb(OBST_COLOR)
else:
    rgb[cmap >= 100] = mcolors.to_rgb(OBST_COLOR)

fig, (ax, axz) = plt.subplots(
    1, 2, figsize=(11.5, 6.8), gridspec_kw={'width_ratios': [1.55, 1], 'wspace': 0.10})


def draw(a, lw_raw, s_raw, lw_pru, s_pru):
    a.imshow(rgb, origin='lower', extent=ext, aspect='equal',
             interpolation='nearest', zorder=1)
    a.plot(raw[:, 0], raw[:, 1], '-', color='royalblue', linewidth=lw_raw,
           alpha=0.55, zorder=3)
    a.scatter(raw[:, 0], raw[:, 1], s=s_raw, color='royalblue', alpha=0.7, zorder=3)
    a.plot(pruned[:, 0], pruned[:, 1], '-', color='crimson', linewidth=lw_pru, zorder=4)
    a.scatter(pruned[:, 0], pruned[:, 1], s=s_pru, facecolors='white',
              edgecolors='crimson', linewidths=1.3, zorder=5)


draw(ax, 2.5, 6, 1.4, 28)
ax.scatter(raw[0, 0], raw[0, 1], marker='s', s=55, color='black', zorder=6)
ax.scatter(goal_pose[0], goal_pose[1], marker='x', s=130,
           color='darkorange', linewidths=2.4, zorder=6)


def point_segment_dist(p, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom == 0.0 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


dev = np.array([min(point_segment_dist(p, a, b)
                    for a, b in zip(pruned[:-1], pruned[1:])) for p in raw])

seg = np.diff(pruned, axis=0)
ang = np.array([np.degrees(np.arccos(np.clip(
    np.dot(seg[i], seg[i + 1]) / (np.linalg.norm(seg[i]) * np.linalg.norm(seg[i + 1])),
    -1.0, 1.0))) for i in range(len(seg) - 1)])
kv = int(np.argmax(ang)) + 1

arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(raw, axis=0).T))])

i_near = int(np.argmin(np.hypot(*(raw - pruned[kv]).T)))
span, pad, minimo = ZOOM_ARC, ZOOM_PAD, ZOOM_MIN

if AT is not None:
    assert 0.0 <= AT <= 1.0, 'Posicao do zoom fora de [0, 1]'
    i_near = int(np.argmin(np.abs(arc - AT * arc[-1])))
    kv = 1 + int(np.argmin(np.hypot(*(pruned[1:-1] - raw[i_near]).T)))

c = raw[i_near]
win = np.abs(arc - arc[i_near]) <= span
stretch = raw[win]

x0, x1 = stretch[:, 0].min() - pad, stretch[:, 0].max() + pad
y0, y1 = stretch[:, 1].min() - pad, stretch[:, 1].max() + pad
if x1 - x0 < minimo:
    cx = 0.5 * (x0 + x1)
    x0, x1 = cx - minimo / 2, cx + minimo / 2
if y1 - y0 < minimo:
    cy = 0.5 * (y0 + y1)
    y0, y1 = cy - minimo / 2, cy + minimo / 2

draw(axz, 1.5, 2, 1.0, 12)
axz.set_xlim(x0, x1)
axz.set_ylim(y0, y1)
axz.set_aspect('equal', adjustable='box')
axz.set_xticks([])
axz.set_yticks([])
for spine in axz.spines.values():
    spine.set_edgecolor('dimgray')
    spine.set_linewidth(1.0)

if x1 - x0 <= CELL_GRID_MAX:
    gx = np.arange(np.floor((x0 - orig[0]) / resolution),
                   np.ceil((x1 - orig[0]) / resolution) + 1) * resolution + orig[0]
    gy = np.arange(np.floor((y0 - orig[1]) / resolution),
                   np.ceil((y1 - orig[1]) / resolution) + 1) * resolution + orig[1]
    axz.set_xticks(gx, minor=True)
    axz.set_yticks(gy, minor=True)
    axz.grid(which='minor', color='dimgray', linewidth=0.4, alpha=0.35, zorder=2)

ax.indicate_inset([x0, y0, x1 - x0, y1 - y0], inset_ax=axz,
                  edgecolor='dimgray', linewidth=1.0, alpha=0.9)

occ_r, occ_c = np.where(cmap >= 100)
xy = np.vstack([raw, pruned, [goal_pose[:2]]])
ax.set_xlim(min(orig[0] + occ_c.min() * resolution, xy[:, 0].min()) - MARGIN,
            max(orig[0] + (occ_c.max() + 1) * resolution, xy[:, 0].max()) + MARGIN)
ax.set_ylim(min(orig[1] + occ_r.min() * resolution, xy[:, 1].min()) - MARGIN,
            max(orig[1] + (occ_r.max() + 1) * resolution, xy[:, 1].max()) + MARGIN)
ax.set_aspect('equal')
ax.set_xlabel('x [m]', fontsize=9)
ax.set_ylabel('y [m]', fontsize=9)
ax.grid(True, linewidth=0.25, alpha=0.5)
ax.tick_params(labelsize=8)

reduction = 100.0 * (1.0 - len(pruned) / len(raw))
ax.set_title(f't = {raw_ts[K]:.1f} s   |   RDP  ε = {EPSILON:g} m   |   '
             f'{len(raw)} → {len(pruned)} pontos  (−{reduction:.1f} %)   |   '
             f'desvio máx. {dev.max():.3f} m', fontsize=10)

handles = [
    Patch(facecolor=OBST_COLOR, edgecolor='none', label='Obstáculo'),
    Patch(facecolor=CMAP_COST(NORM_COST(35.0)), edgecolor='#9aa1a8', linewidth=0.5,
          label='Inflação'),
    Line2D([], [], color='royalblue', linewidth=2.5, alpha=0.55,
           marker='o', markersize=3, label=f'Caminho bruto A* ({len(raw)} pts)'),
    Line2D([], [], color='crimson', linewidth=1.4, marker='o', markersize=6,
           markerfacecolor='white', markeredgecolor='crimson',
           label=f'RDP ε = {EPSILON:g} m ({len(pruned)} pts)'),
    Line2D([], [], linestyle='none', marker='s', color='black', markersize=6,
           label='Início'),
    Line2D([], [], linestyle='none', marker='x', color='darkorange',
           markersize=9, markeredgewidth=2.4, label='Objetivo'),
]
ax.legend(handles=handles, loc='lower right', fontsize=8, framealpha=0.9)

plt.tight_layout()


out_file = OUT / f'path_refinement'
plt.savefig(out_file.with_suffix('.png'), bbox_inches='tight', dpi=150)
plt.savefig(out_file.with_suffix('.eps'), bbox_inches='tight')

print(f'Saved: {out_file}.png / .eps')
plt.show()
