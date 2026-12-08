"""Export the BPL Library (library.mat, a MATLAB classdef object) and the
skeleton circle masks to a flat binary file read by the C++ port.

Usage: python3 export_bpl_library.py <pmf_root> <out.bin>

File format: magic 'PMFLIB1\\0', uint32 count, then records of
  uint32 name_len, name bytes, uint32 ndims, uint32 dims[ndims], float64 data
  (column-major, MATLAB order).
"""
import struct
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import matmcos  # noqa: E402


def un(v):
    while isinstance(v, np.ndarray) and v.dtype == object and v.size == 1:
        v = v.ravel()[0]
    return v


def main(root, out):
    lib = matmcos.read_mat(f'{root}/models/character/library.mat')['lib']
    L = {k: un(v) for k, v in lib.items()}
    sh, sc, rel, tv, af = (un(L[k]) for k in ('shape', 'scale', 'rel', 'tokenvar', 'affine'))
    rec = {
        'shape.mu': sh['mu'], 'shape.vsd': sh['vsd'], 'shape.mixprob': sh['mixprob'],
        'scale.theta': sc['theta'],
        'logT': L['logT'], 'logStart': L['logStart'], 'pkappa': L['pkappa'], 'pmat_nsub': L['pmat_nsub'],
        'newscale': L['newscale'],
        'rel.sigma_x': rel['sigma_x'], 'rel.sigma_y': rel['sigma_y'], 'rel.mixprob': rel['mixprob'],
        'tokenvar.sigma_shape': tv['sigma_shape'], 'tokenvar.sigma_invscale': tv['sigma_invscale'],
        'tokenvar.sigma_attach': tv['sigma_attach'],
        'affine.mu_scale': af['mu_scale'], 'affine.Sigma_scale': af['Sigma_scale'],
        'affine.mu_xtranslate': af['mu_xtranslate'], 'affine.mu_ytranslate': af['mu_ytranslate'],
        'affine.sigma_xtranslate': af['sigma_xtranslate'], 'affine.sigma_ytranslate': af['sigma_ytranslate'],
        'int_eval_marg': L['int_eval_marg'], 'prob_eval_marg': L['prob_eval_marg'],
    }
    sp = un(L['Spatial'])
    shl = un(sp['list_SH'])
    shl = list(shl.ravel()) if isinstance(shl, np.ndarray) else [shl]
    rec['spatial.count'] = np.array([[len(shl)]], dtype=float)
    for i, h in enumerate(shl):
        h = {k: un(v) for k, v in un(h).items()}
        for f in ('logpYX', 'xlab', 'ylab', 'rg_bin'):
            rec[f'spatial.{i + 1}.{f}'] = h[f]
    masks = sio.loadmat(f'{root}/models/character/bottomup/skeleton/circle_masks.mat')['list_mask'].ravel()
    rec['mask.count'] = np.array([[len(masks)]], dtype=float)
    for i, m in enumerate(masks):
        rec[f'mask.{i + 1}'] = np.asarray(m, dtype=float)

    with open(out, 'wb') as f:
        f.write(b'PMFLIB1\0')
        f.write(struct.pack('<I', len(rec)))
        for name, v in rec.items():
            a = np.asarray(v, dtype=float)
            if a.ndim < 2:
                a = a.reshape(1, -1) if a.ndim == 1 else a.reshape(1, 1)
            nb = name.encode()
            f.write(struct.pack('<I', len(nb)) + nb)
            f.write(struct.pack('<I', a.ndim) + struct.pack(f'<{a.ndim}I', *a.shape))
            f.write(np.asfortranarray(a).tobytes(order='F'))
            print(f'{name:28s} {a.shape}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
