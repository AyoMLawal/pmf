"""Plot a PMF fit result folder (data.ply + model_points.ply) as a PNG.

Usage: python3 plot_fit.py <result_dir> <out.png> [title]
"""
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_ascii_ply(path):
    with open(path) as f:
        n = 0
        while True:
            line = f.readline()
            if line.startswith('element vertex'):
                n = int(line.split()[2])
            if line.startswith('end_header'):
                break
        pts = np.loadtxt(f, max_rows=n, usecols=(0, 1, 2)) if n else np.zeros((0, 3))
    return np.atleast_2d(pts)


def read_mesh(path):
    import os
    if not os.path.exists(path):
        return None
    with open(path) as f:
        nv = nf = 0
        while True:
            line = f.readline()
            if line.startswith('element vertex'):
                nv = int(line.split()[2])
            if line.startswith('element face'):
                nf = int(line.split()[2])
            if line.startswith('end_header'):
                break
        verts = np.array([list(map(float, f.readline().split()[:3])) for _ in range(nv)])
        faces = []
        for _ in range(nf):
            v = f.readline().split()
            k = int(v[0])
            faces.append([int(x) for x in v[1:1 + k]])
    return verts, faces


def main(d, out, title=''):
    data = read_ascii_ply(f'{d}/data.ply')
    model = read_ascii_ply(f'{d}/model_points.ply')
    rng = np.random.default_rng(0)
    if len(data) > 40000:
        data = data[rng.choice(len(data), 40000, replace=False)]
    if len(model) > 20000:
        model = model[rng.choice(len(model), 20000, replace=False)]
    fig = plt.figure(figsize=(12, 5.2))
    views = [(20, -60), (90, -90)] if len(sys.argv) < 5 else [tuple(map(float, v.split(','))) for v in sys.argv[4:6]]
    for k, (el, az) in enumerate(views):
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.scatter(*data.T, s=0.3, c='0.35', alpha=0.35, depthshade=False, label='data')
        mesh = read_mesh(f'{d}/model_mesh.ply')
        if mesh is not None:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            verts, faces = mesh
            pc = Poly3DCollection([verts[f] for f in faces], facecolor=(0.86, 0.2, 0.25, 0.35),
                                  edgecolor=(0.6, 0.05, 0.1, 0.8), linewidths=0.4)
            ax.add_collection3d(pc)
            ax.plot([], [], color='crimson', label='fitted model (faces)')
        else:
            ax.scatter(*model.T, s=0.6, c='crimson', alpha=0.6, depthshade=False, label='fitted model')
        ax.view_init(el, az)
        allp = np.vstack([data, model])
        c, r = allp.mean(0), (allp.max(0) - allp.min(0)).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_title(f'view elev={el:g} azim={az:g}', fontsize=10)
        if k == 0:
            ax.legend(loc='upper left', markerscale=12, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '')
