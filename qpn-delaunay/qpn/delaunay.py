"""Delaunay triangulation task: data, target sequences, decoding mask and metrics."""
import os

import numpy as np
import torch
from scipy.spatial import Delaunay

SPLIT_SEED = {'train': 201000, 'val': 202000, 'test': 203000}   # n is added to the seed


def triangulate(points):
    """Correct triangulation: triangles with increasing indices (0-based), in lexicographic order."""
    return sorted(tuple(sorted(int(i) for i in s)) for s in Delaunay(points.astype(np.float64)).simplices)


class DelaunayTask:
    """Output sequence: the triangles one after another (point indices 1..n), then the end symbol 0.

    The mask only enforces a valid format: increasing indices within a triangle, a first index that does
    not decrease from one triangle to the next, and the end symbol only after a complete triangle.
    It depends only on the previous outputs.
    """

    def max_len(self, n):
        return 3 * (2 * n - 5) + 1              # at most 2n - 5 triangles

    def init_state(self, B, n):
        return {'n': n, 'done': torch.zeros(B, dtype=torch.bool),
                'prev': torch.zeros(B, dtype=torch.long), 'first': torch.ones(B, dtype=torch.long)}

    def forbidden(self, st, t):
        """Boolean mask (B, n+1) of the pointers that are not allowed at step t."""
        n, k = st['n'], t % 3
        j = torch.arange(n + 1)[None].expand(len(st['prev']), -1)
        if k == 0:                              # first index of a triangle, or the end symbol
            m = (j < st['first'][:, None]) | (j > n - 2)
            m[:, 0] = t == 0
        else:                                   # second or third index
            m = (j <= st['prev'][:, None]) | (j > n - 2 + k)
            m[:, 0] = True
        m[st['done']] = True
        m[st['done'], 0] = False
        return m

    def update(self, st, idx, t):
        if t % 3 == 0:
            st['first'] = torch.where(idx > 0, idx, st['first'])
        st['prev'] = idx
        st['done'] = st['done'] | (idx == 0)

    def metrics(self, points, predictions):
        """accuracy: the complete triangulation is correct. coverage: fraction of correct triangles found."""
        acc, cov = [], []
        for P, seq in zip(points, predictions):
            true = set(triangulate(P))
            seq = [int(s) - 1 for s in seq]
            seq = seq[:seq.index(-1)] if -1 in seq else seq
            pred = {tuple(seq[i:i + 3]) for i in range(0, len(seq) - len(seq) % 3, 3)}
            acc.append(pred == true)
            cov.append(len(pred & true) / len(true))
        return {'accuracy': float(np.mean(acc)), 'coverage': float(np.mean(cov))}


def make_dataset(n, size, seed):
    """Points drawn uniformly from the unit square, and target sequences padded with -1."""
    points = np.random.default_rng(seed).random((size, n, 2))
    seqs = [[i + 1 for tri in triangulate(P) for i in tri] + [0] for P in points]
    target = np.full((size, max(map(len, seqs))), -1, dtype=np.int64)
    for row, s in zip(target, seqs):
        row[:len(s)] = s
    return points.astype(np.float32), target


def get_data(n, split, size, data_dir='data'):
    """Generate a dataset once and keep it in `data_dir`."""
    path = os.path.join(data_dir, f'delaunay_{split}_n{n}_{size}.npz')
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        points, target = make_dataset(n, size, SPLIT_SEED[split] + n)
        tmp = f'{path}.{os.getpid()}.npz'       # rename at the end, so parallel runs never read half a file
        np.savez(tmp, points=points, target=target)
        os.replace(tmp, path)
    with np.load(path) as z:
        return z['points'], z['target']
