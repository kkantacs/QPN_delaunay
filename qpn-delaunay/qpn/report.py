"""Tables and figures of the paper."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

NAMES = {'qpn': 'QPN', 'ptr': 'Ptr-Net'}
STYLE = {'qpn': dict(ls='-', marker='o', mfc='k', label='Our QPN'),
         'ptr': dict(ls='--', marker='s', mfc='w', label='Ptr-Net')}
RC = {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9, 'pdf.fonttype': 42,
      'axes.spines.top': False, 'axes.spines.right': False}


def values(runs, kind, size, metric):
    """Test results in percent, one value per seed."""
    return np.array([100 * r[metric] for r in runs if r['kind'] == kind and r['size'] == size])


def summary(runs):
    """Mean and standard deviation over the seeds, with p-values of Welch's t-test."""
    rows = []
    for size in sorted({r['size'] for r in runs}):
        row = {}
        for kind, name in NAMES.items():
            row[f'{name} params'] = next(r['params'] for r in runs if r['kind'] == kind and r['size'] == size)
        for metric in ('coverage', 'accuracy'):
            a, b = (values(runs, kind, size, metric) for kind in NAMES)
            row[f'QPN {metric}'] = f'{a.mean():.1f} ± {a.std(ddof=1):.1f}'
            row[f'Ptr-Net {metric}'] = f'{b.mean():.1f} ± {b.std(ddof=1):.1f}'
            row[f'p ({metric})'] = round(float(ttest_ind(a, b, equal_var=False).pvalue), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _save(fig, out):
    if out:
        fig.savefig(out + '.pdf', bbox_inches='tight')
        fig.savefig(out + '.png', dpi=300, bbox_inches='tight')


def plot_training_curves(runs, n, out=None):
    """Mean training loss, validation accuracy and validation coverage over the seeds."""
    panels = [('loss', 1, 'Training loss'), ('accuracy', 100, 'Validation accuracy (%)'),
              ('coverage', 100, 'Validation coverage (%)')]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.3))
        for ax, (key, scale, label) in zip(axes, panels):
            for kind in NAMES:
                y = scale * np.array([[h[key] for h in r['history']] for r in runs if r['kind'] == kind])
                ax.plot(np.arange(1, y.shape[1] + 1), y.mean(0), color='k', lw=1.2,
                        ls=STYLE[kind]['ls'], label=STYLE[kind]['label'])
            ax.set(xlabel='Epoch', ylabel=label)
        axes[0].legend(frameon=False, title=f'$n = {n}$')
        fig.tight_layout(w_pad=3)
        _save(fig, out)
    return fig


def plot_parameter_sweep(runs, sizes=range(800, 1501, 100), out=None):
    """Test accuracy and coverage against the number of parameters (mean and standard deviation)."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
        for ax, metric in zip(axes, ('accuracy', 'coverage')):
            for kind in NAMES:
                x = [next(r['params'] for r in runs if r['kind'] == kind and r['size'] == s) for s in sizes]
                v = [values(runs, kind, s, metric) for s in sizes]
                ax.errorbar(x, [a.mean() for a in v], yerr=[a.std(ddof=1) for a in v], color='k', ms=4.5,
                            lw=1.2, elinewidth=0.8, capsize=2.5, **STYLE[kind])
            ax.set(xlabel='Number of trainable parameters', ylabel=f'Test {metric} (%)', xticks=list(sizes))
            ax.tick_params(axis='x', labelsize=8)
        axes[0].legend(frameon=False, title='$n = 4$', loc='lower center', bbox_to_anchor=(0.38, -0.02))
        fig.tight_layout(w_pad=3)
        _save(fig, out)
    return fig
