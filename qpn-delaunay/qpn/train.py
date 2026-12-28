"""Training, test and learning-rate search."""
import json
import os
import time

import numpy as np
import torch

from .config import EXPERIMENTS, LR_GRID
from .delaunay import DelaunayTask, get_data
from .models import QPN, PtrNet, count_parameters

TASK = DelaunayTask()


def build_model(kind, model_cfg):
    return {'qpn': QPN, 'ptr': PtrNet}[kind](**model_cfg)


@torch.no_grad()
def evaluate(model, points, batch_size=1000):
    pred = []
    for i in range(0, len(points), batch_size):
        pred += model(torch.from_numpy(points[i:i + batch_size]), TASK).tolist()
    return TASK.metrics(points, pred)


def train_one(kind, model_cfg, cfg, seed, lr=None, verbose=False, data_dir='data'):
    """Train one model with teacher forcing, and keep the checkpoint with the best validation score.
    Returns the model and a dictionary with the training history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(kind, model_cfg)
    lr = cfg['lr'][kind] if lr is None else lr
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'])
    points, target = get_data(cfg['n'], 'train', cfg['train_size'], data_dir)
    val_points, _ = get_data(cfg['n'], 'val', cfg['val_size'], data_dir)

    best, best_state, history, start = -1.0, None, [], time.time()
    for epoch in range(1, cfg['epochs'] + 1):
        order, losses = np.random.permutation(len(points)), []
        for i in range(0, len(points), cfg['batch_size']):
            idx = order[i:i + cfg['batch_size']]
            logp, real = model(torch.from_numpy(points[idx]), TASK, torch.from_numpy(target[idx]))
            loss = -(logp * real).sum() / real.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        val = evaluate(model, val_points)
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), **val})
        if verbose:
            print(f"  epoch {epoch:2d}  loss {history[-1]['loss']:.4f}  val accuracy {val['accuracy']:.3f}"
                  f"  val coverage {val['coverage']:.3f}")
        score = val['accuracy'] + 0.1 * val['coverage']
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {'kind': kind, 'seed': seed, 'params': count_parameters(model), 'lr': lr,
                   'minutes': (time.time() - start) / 60, 'history': history}


def _runs(name, cfg, out_dir):
    """All runs of an experiment with their settings and the path of their files (without extension)."""
    for kind, size, model_cfg in cfg['models']:
        for seed in cfg['seeds']:
            info = {'kind': kind, 'size': size, 'seed': seed, 'model': model_cfg,
                    'settings': {k: v for k, v in cfg.items() if k not in ('models', 'seeds')}}
            yield info, os.path.join(out_dir, name, f'{kind}_{size}_seed{seed}')


def _load_run(stem, info):
    with open(stem + '.json') as f:
        run = json.load(f)
    assert all(run[k] == v for k, v in info.items()), \
        f'{stem}.json was made with other settings; delete it or use another out_dir'
    return run


def train_experiment(name, out_dir='runs', data_dir='data', cfg=None, verbose=False):
    """Train all models and seeds of an experiment and save each trained model. Finished runs are skipped,
    so an interrupted experiment continues where it stopped."""
    cfg = cfg or EXPERIMENTS[name]
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)
    for info, stem in _runs(name, cfg, out_dir):
        label = f"{info['kind']}, about {info['size']} parameters, seed {info['seed']}"
        if os.path.exists(stem + '.json'):
            _load_run(stem, info)
            print(f'{label}: already trained', flush=True)
            continue
        model, run = train_one(info['kind'], info['model'], cfg, info['seed'], verbose=verbose, data_dir=data_dir)
        torch.save(model.state_dict(), stem + '.pt')
        with open(stem + '.json.tmp', 'w') as f:
            json.dump({**run, **info}, f)
        os.replace(stem + '.json.tmp', stem + '.json')
        print(f"{label}: trained in {run['minutes']:.1f} min", flush=True)


def test_experiment(name, out_dir='runs', data_dir='data', cfg=None):
    """Load the trained models of an experiment and test them with greedy decoding on the test set.
    Returns one dictionary per run with the accuracy, the coverage and the training history."""
    cfg = cfg or EXPERIMENTS[name]
    points, _ = get_data(cfg['n'], 'test', cfg['test_size'], data_dir)
    runs = []
    for info, stem in _runs(name, cfg, out_dir):
        if not os.path.exists(stem + '.json'):
            raise FileNotFoundError(f'{stem}.json not found; train the experiment first')
        run = _load_run(stem, info)
        model = build_model(info['kind'], info['model'])
        model.load_state_dict(torch.load(stem + '.pt', weights_only=True))
        run.update(evaluate(model, points))
        runs.append(run)
        print(f"{info['kind']} {run['params']} parameters, seed {info['seed']}: "
              f"accuracy {100 * run['accuracy']:.1f}%, coverage {100 * run['coverage']:.1f}%", flush=True)
    return runs


def lr_search(name, seeds=(0, 1, 2), data_dir='data'):
    """Mean over the seeds of the best validation coverage (%) for every learning rate of the grid."""
    cfg, table = EXPERIMENTS[name], {}
    for kind, _, model_cfg in cfg['models']:
        for lr in LR_GRID:
            best = [max(h['coverage'] for h in
                        train_one(kind, model_cfg, cfg, s, lr=lr, data_dir=data_dir)[1]['history'])
                    for s in seeds]
            table[kind, lr] = 100 * float(np.mean(best))
            print(f'{kind} learning rate {lr}: validation coverage {table[kind, lr]:.1f}%', flush=True)
    return table
