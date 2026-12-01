"""Regenerate independent, title-free paper panels from the frozen evidence CSVs."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text

NAVY, BLUE, TEAL, LIGHT = '#183B56', '#367DB0', '#25A6A0', '#CEE8EC'
FONT_SIZE_INCREMENT = 1.5


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
        'font.weight': 'bold', 'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'axes.labelcolor': NAVY, 'text.color': NAVY, 'xtick.color': NAVY,
        'ytick.color': NAVY, 'axes.edgecolor': '#9BB7C5',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlepad': 0, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
        'legend.frameon': False, 'grid.color': '#DCE7EC'})


def emphasize_text(fig):
    """Increase and embolden every visible text element in a manuscript figure."""
    for text in fig.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() + FONT_SIZE_INCREMENT)
        text.set_fontweight('bold')


def canvas():
    fig, ax = plt.subplots(figsize=(4.7, 3.25), layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.65, linewidth=.6)
    return fig, ax


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    emphasize_text(fig)
    for ext in ['pdf', 'png']:
        fig.savefig(stem.with_suffix('.' + ext), dpi=600)
    plt.close(fig)


def build(evidence):
    style()
    evidence = Path(evidence)
    out = evidence / 'figures'
    curves = pd.read_csv(evidence / 'dimension_curves.csv')
    for route, data in curves.groupby('route', sort=False):
        fig, ax = canvas()
        x = data.k.to_numpy()
        sensitivity = 100 * data.sensitivity_upper_conditional.to_numpy()
        finite = 100 * data.functional_rms_relative.to_numpy()
        ax.axhspan(.1, 10, color=LIGHT, alpha=.40)
        ax.fill_between(x, .1, np.maximum(.1, sensitivity), color=BLUE, alpha=.10)
        ax.plot(x, sensitivity, color=BLUE, lw=1.7, label='Sensitivity upper bound')
        ax.plot(x, finite, color=TEAL, lw=1.5, linestyle='--', label='Finite-change RMS')
        ax.axhline(10, color=NAVY, lw=1, linestyle=':')
        passing = data[data.passes_provisional_validation.eq(True)]
        if len(passing):
            k = int(passing.k.min())
            ax.axvline(k, color=NAVY, lw=1.1, linestyle='-.')
            ax.scatter([k], [finite[np.flatnonzero(x == k)[0]]], color=TEAL, edgecolor='white', s=48, zorder=5)
            note = f'First joint pass: k = {k}'
        else:
            note = 'No jointly passing dimension'
        ax.text(.97, .96, note, ha='right', va='top', transform=ax.transAxes,
                fontsize=8, bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=3))
        ax.set(xlabel='Retained dimension k', ylabel='Validation loss (%)', yscale='log',
               xlim=(1, x.max()), ylim=(.1, max(210, np.nanmax(finite)*1.4)))
        ax.legend(loc='upper right', bbox_to_anchor=(1, .86), fontsize=7)
        save(fig, out / f'dimension_{route}')
    mc = pd.read_csv(evidence / 'measured_simulation.csv')
    measured = mc[mc.ok.gt(0)]
    fig, ax = canvas()
    y = measured.measured_vs_true_propagation_retention_mean.to_numpy()
    se = measured.measured_vs_true_propagation_retention_mcse.to_numpy()
    colors = [BLUE] * len(y)
    colors[-1] = TEAL
    ax.bar(measured.scenario, y, color=colors, width=.62, edgecolor='white')
    ax.errorbar(measured.scenario, y, yerr=1.96*se, fmt='none', color=NAVY, capsize=3, lw=1)
    for i, value in enumerate(y):
        ax.text(i, value+.025, f'{value:.3f}', ha='center', fontsize=8)
    ax.set(xlabel='Simulation scenario', ylabel='Mean propagation retention', ylim=(0, .78))
    save(fig, out / 'simulation_retention')
    null = measured[measured.null_n.gt(0)]
    fig, ax = canvas()
    p = null.null_rejections.to_numpy()/null.null_n.to_numpy()
    ax.axhspan(0, .05, color=LIGHT, alpha=.6)
    ax.axhline(.05, color=NAVY, linestyle=':', lw=1.2, label='Nominal 5%')
    ax.vlines(np.arange(len(p)), .05, p, color=LIGHT, lw=8)
    ax.errorbar(np.arange(len(p)), p, yerr=np.vstack([p-null.null_wilson_lower.to_numpy(), null.null_wilson_upper.to_numpy()-p]),
                fmt='o', color=TEAL, ecolor=NAVY, capsize=5, markersize=8)
    for i, (value, row) in enumerate(zip(p, null.itertuples())):
        ax.text(i, value+.065, f'{100*value:.1f}%\n{row.null_rejections}/{row.null_n}', ha='center', fontsize=8)
    ax.set(xticks=np.arange(len(p)), xticklabels=null.scenario, xlabel='Channel-null scenario',
           ylabel='Conditional rejection frequency', ylim=(0, 1.12), xlim=(-.6, len(p)-.4))
    ax.legend(loc='upper left', fontsize=8)
    save(fig, out / 'simulation_rejections')

    # Separate pricing improvement from omission control on declared samples.
    pairs = pd.read_csv(evidence / 'pricing.csv')
    pricing = pairs[pairs.comparison_id.eq('op_vs_base_pricing')].set_index('route')
    omission = pd.read_csv(evidence / 'omission.csv').set_index('route')
    routes = ['P', 'S', 'P49', 'China']
    labels = ['P', 'S', 'P-49*', 'China']
    fig, ax = canvas()
    for i, route in enumerate(routes):
        row = pricing.loc[route]
        base, op = row.right_loss, row.left_loss
        ax.plot([base, op], [i, i], color=LIGHT, linewidth=7, solid_capstyle='round')
        ax.scatter(base, i, marker='o', s=48, color=BLUE, edgecolor='white', zorder=4,
                   label='Benchmark' if i == 0 else None)
        ax.scatter(op, i, marker='D', s=42, color=TEAL, edgecolor='white', zorder=5,
                   label='Retained news' if i == 0 else None)
        ax.annotate(f'{base:.2f}', (base, i), xytext=(0, 10), textcoords='offset points',
                    ha='center', fontsize=7, color=BLUE)
        ax.annotate(f'{op:.2f}', (op, i), xytext=(0, -15), textcoords='offset points',
                    ha='center', fontsize=7, color=TEAL)
        ax.text(218, i, f'{row.delta:+.2f}', va='center', ha='right', fontsize=8, color=NAVY)
    ax.set(yticks=range(4), yticklabels=[f'{label}  (T={int(pricing.loc[route].n_months)})'
                                      for label, route in zip(labels, routes)],
           xlabel='Mean-residual pricing loss (bps/month)', xlim=(25, 225), ylim=(3.55, -.85))
    ax.text(218, -.55, 'Change', ha='right', fontsize=8)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=2, fontsize=7)
    ax.grid(False, axis='y')
    ax.grid(axis='x', alpha=.5)
    save(fig, out / 'pricing_benchmark_comparison')

    fig, ax = canvas()
    ax.axvspan(-145, 0, color=LIGHT, alpha=.45)
    ax.axvline(0, color=NAVY, lw=.8)
    ax.axvline(5, color=TEAL, lw=1.3, ls='--', label='Omission margin: +5 bps')
    for i, route in enumerate(routes):
        row = omission.loc[route]
        point = row.delta_op_all_bps_month
        lo, hi = row.lower_one_sided_bps_month, row.upper_one_sided_bps_month
        if np.isfinite(lo) and np.isfinite(hi):
            # One-sided bounds are not a two-sided 95% interval.
            ax.plot([lo, hi], [i, i], color=BLUE, lw=2)
            ax.scatter([lo, hi], [i, i], marker='|', color=BLUE, s=65)
            note = f'{point:+.2f}; U={hi:.2f}'
        else:
            note = f'{point:+.2f}; bound unavailable'
        ax.scatter(point, i, marker='D' if route == 'P49' else 'o', color=TEAL,
                   s=45, edgecolor='white', zorder=4)
        ax.annotate(note, (point, i), xytext=(0, 12), textcoords='offset points',
                    ha='center', fontsize=7)
    ax.set(yticks=range(4), yticklabels=labels, ylim=(3.55, -.6), xlim=(-145, 95),
           xlabel='Retained minus complete-news loss (bps/month)')
    ax.grid(False, axis='y')
    ax.grid(axis='x', alpha=.5)
    ax.legend(loc='lower left', fontsize=7)
    save(fig, out / 'pricing_omission_bounds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    build(parser.parse_args().evidence)
