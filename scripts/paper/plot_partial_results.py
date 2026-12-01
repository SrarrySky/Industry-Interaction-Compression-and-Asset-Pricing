"""Plot selected-dimension densities from a bootstrap summary."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from build_bootstrap_evidence import ROUTES, read_json
from matplotlib.ticker import MaxNLocator
from plot_paper_figures import BLUE, NAVY, canvas, emphasize_text, style
from scipy.special import logsumexp, ndtr


def select_histogram(values, limit):
    """Minimize the leave-one-out least-squares criterion over integer widths."""
    n = len(values)
    best_score = np.inf
    for width in range(1, limit + 1):
        edges = np.r_[np.arange(.5, limit + .5, width), limit + .5]
        counts, _ = np.histogram(values, bins=edges)
        widths = np.diff(edges)
        density = counts / (n * widths)
        integrated_square = np.dot(density**2, widths)
        loo_average = np.sum(counts * (counts - 1) / widths) / (n * (n - 1))
        score = integrated_square - 2 * loo_average
        if score < best_score:
            best_score = score
            best = width, edges, density
    return best


def fit_bounded_kde(values, limit):
    """Fit Gaussian kernels normalized on the searched dimension range."""
    pairwise = -.5 * np.subtract.outer(values, values)**2
    np.fill_diagonal(pairwise, -np.inf)

    def enclosed_mass(bandwidth):
        return ndtr((limit + .5 - values) / bandwidth) - ndtr((.5 - values) / bandwidth)

    def loo_log_likelihood(bandwidth):
        log_kernel = pairwise / bandwidth**2 - np.log(enclosed_mass(bandwidth))
        return logsumexp(log_kernel, axis=1).mean() - np.log(bandwidth)

    bandwidth = max(np.geomspace(1, limit, 128), key=loo_log_likelihood)
    grid = np.linspace(.5, limit + .5, 1_201)
    offsets = np.subtract.outer(grid, values) / bandwidth
    kernel = np.exp(-.5 * offsets**2) / (np.sqrt(2 * np.pi) * bandwidth)
    return bandwidth, grid, (kernel / enclosed_mass(bandwidth)).mean(axis=1)


def draw_snapshot_panel(stem, route, summary, histogram, kde, y_max):
    _, edges, heights = histogram
    _, grid, density = kde
    with plt.rc_context({'savefig.bbox': None}):
        fig, ax = canvas()
        fig.set_size_inches(4.7, 2.57)
        ax.bar(edges[:-1], 100 * heights, np.diff(edges), align='edge', color=BLUE,
               alpha=.58, edgecolor='white', linewidth=.32, label='Histogram')
        ax.plot(grid, 100 * density, color=NAVY, lw=1.6, label='Gaussian KDE')
        ax.set(xlim=(0, edges[-1]), ylim=(0, y_max), xlabel='First passing dimension',
               ylabel='Density (% per dimension)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_yticks(np.linspace(0, y_max, 6))
        ax.text(.97, .95, f'{summary["passing"]}/{summary["completed"]} passing',
                transform=ax.transAxes, ha='right', va='top', fontsize=8)
        if route == 'P':
            ax.legend(loc='upper right', bbox_to_anchor=(.98, .83), fontsize=8,
                      borderaxespad=.25, handlelength=1.6, handletextpad=.5, labelspacing=.38)
        stem.parent.mkdir(parents=True, exist_ok=True)
        emphasize_text(fig)
        fig.savefig(stem.with_suffix('.pdf'), metadata={'CreationDate': None})
        fig.savefig(stem.with_suffix('.png'), dpi=600)
        plt.close(fig)


def plot_snapshot(snapshot, routes, output):
    summaries = read_json(snapshot)["routes"]
    distributions = {}
    for route in routes:
        summary = summaries[route]
        values = np.asarray([k for k in summary["selected_dimensions"] if k is not None], dtype=float)
        if len(values) == 0:
            print(f"{route}: no passing draws for a conditional density")
            continue
        limit = summary['search_limit']
        histogram = select_histogram(values, limit)
        kde = fit_bounded_kde(values, limit)
        distributions[route] = (summary, histogram, kde)

    if not distributions:
        return
    peak = max(max(histogram[2].max(), kde[2].max()) for _, histogram, kde in distributions.values())
    y_max = 5 * np.ceil(1.05 * 100 * peak / 5)
    for route, (summary, histogram, kde) in distributions.items():
        draw_snapshot_panel(output.with_name(output.name + '_' + route), route,
                            summary, histogram, kde, y_max)
        print(f'{route}: {summary["passing"]}/{summary["completed"]} passing; '
              f'bin width = {histogram[0]}, KDE bandwidth = {kde[0]:.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=ROUTES)
    parser.add_argument("--output", type=Path, required=True, help="Output filename prefix")
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    style()
    plot_snapshot(args.snapshot, args.routes, args.output)


if __name__ == "__main__":
    main()
