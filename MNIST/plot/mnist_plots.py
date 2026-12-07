"""MNIST tables (main text, Table 1, Tables S1-S3, layered) and Figure 3.

Mean and SD over the 10 runs of each setting; SD is the population SD (ddof=0).
"""
from pathlib import Path
import argparse
import json
import pandas as pd
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

HERE = Path(__file__).resolve().parents[1]


def load():
    experiments = pd.read_csv(HERE / 'data/experiments.csv')
    runs = pd.read_csv(HERE / 'data/runs.csv')
    runs['accuracy_percent'] = 100 * runs.test_accuracy_fraction
    return runs.merge(experiments, on='experiment_id', validate='many_to_one')


def tables(output=None):
    rows = load()
    results = {}
    for study in ['baseline', 'layered', 'methods', 'precision', 'parameter_budget']:
        groups = rows[rows.study == study].groupby('label', sort=True)
        table = groups.accuracy_percent.agg(mean_percent='mean', SD_percent=lambda v: v.std(ddof=0),
                                            runs='count').reset_index()
        if study == 'precision':
            steps = groups.prediction_steps.agg(prediction_steps_mean='mean',
                                                prediction_steps_SD=lambda v: v.std(ddof=0))
            table = table.merge(steps, on='label')
            table['bits'] = table.label.map(lambda s: 32 if s == 'FP32' else int(s.split('-')[0]))
            table = table.sort_values('bits', ascending=False)
        if study == 'parameter_budget':
            settings = groups.first()[['parameter_budget', 'ranks', 'supplementary_units']]
            train = groups.train_accuracy_fraction.agg(train_mean_percent=lambda v: 100 * v.mean(),
                                                       train_SD_percent=lambda v: 100 * v.std(ddof=0))
            table = table.merge(settings, on='label').merge(train, on='label')
            table['parameter_budget'] = table.parameter_budget.astype(int)
            table['rank'] = table.ranks.map(lambda s: json.loads(s)[0])
            table['dynamic_units'] = table.supplementary_units.map(lambda s: json.loads(s)[0] + 10)
            table = table.sort_values(['parameter_budget', 'rank'])[
                ['parameter_budget', 'rank', 'dynamic_units', 'train_mean_percent', 'train_SD_percent',
                 'mean_percent', 'SD_percent', 'runs']]
        results[study] = table

    # Figure 3: rank sweep (N_h = 500) and hidden-unit sweep (K ~ 0.7 N_h); the baseline is the reference point.
    figure = []
    for label, group in rows[rows.study == 'figure3'].groupby('label'):
        panel = 'rank' if label.startswith('Rank_') else 'hidden'
        coordinate = json.loads(group.ranks.iloc[0] if panel == 'rank' else group.supplementary_units.iloc[0])[0]
        figure.append(dict(panel=panel, coordinate=coordinate, values=group.accuracy_percent))
    baseline = rows.loc[rows.study == 'baseline', 'accuracy_percent']
    figure += [dict(panel='rank', coordinate=355, values=baseline), dict(panel='hidden', coordinate=500, values=baseline)]
    results['rank_hidden'] = pd.DataFrame([
        dict(panel=f['panel'], coordinate=f['coordinate'], mean_percent=f['values'].mean(),
             SD_percent=f['values'].std(ddof=0), minimum_percent=f['values'].min(),
             maximum_percent=f['values'].max(), runs=len(f['values'])) for f in figure
    ]).sort_values(['panel', 'coordinate'])

    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for name, table in results.items():
            table.to_csv(output / (name + '_summary.csv'), index=False)
    return results


def rank_hidden_figure(table):
    with plt.rc_context():
        BLUE, DARK, RED = "#1769aa", "#4a4a4a", "#c43535"
        plt.rcParams.update({
            "font.family": "serif", "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif", "font.size": 9,
            "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
            "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42,
            "xtick.direction": "in", "ytick.direction": "in",
        })
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.55))
        fig.subplots_adjust(left=.075, right=.985, bottom=.16, top=.83, wspace=.30)

        def draw(ax, data, reference, small=False):
            marker = 2.4 if small else 3.2
            cap = 1.2 if small else 2.
            ax.plot(data.coordinate, data.mean_percent, color=BLUE, lw=.9, zorder=2)
            for selected, color in [(data[data.coordinate != reference], BLUE),
                                    (data[data.coordinate == reference], RED)]:
                ax.errorbar(selected.coordinate, selected.mean_percent, yerr=selected.SD_percent,
                            fmt="o", ls="none", color=color, ms=marker, mew=.6,
                            elinewidth=.7, capsize=cap, capthick=.7, zorder=4)
            for column in ["maximum_percent", "minimum_percent"]:
                ax.plot(data.coordinate, data[column], ls=":", marker="None", color=DARK,
                        lw=.75 if small else .9, zorder=1)
            ax.set_xscale("log")
            ax.tick_params(which="major", length=3, width=.65)
            ax.tick_params(which="minor", length=1.8, width=.5)

        rank = table[table.panel == "rank"].sort_values("coordinate")
        hidden = table[table.panel == "hidden"].sort_values("coordinate")
        draw(axes[0], rank, 355)
        draw(axes[1], hidden, 500)
        axes[0].set(xlim=(4, 650), ylim=(15, 112), xlabel=r"Rank $K$", ylabel="Test accuracy (%)")
        axes[0].set_yticks([20, 40, 60, 80, 100])
        axes[1].set(xlim=(13, 1250), ylim=(89, 99), xlabel=r"Hidden units $N_h$", ylabel="Test accuracy (%)")
        axes[1].set_yticks([90, 92, 94, 96, 98])
        for ax, values in [(axes[0], [5, 10, 20, 30, 100, 200, 500]),
                           (axes[1], [16, 32, 64, 128, 256, 500, 1000])]:
            ax.xaxis.set_major_locator(FixedLocator(values))
            ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in values]))
            ax.xaxis.set_minor_locator(NullLocator())
        for ax, letter in zip(axes, ["a)", "b)"]):
            ax.text(-.13, 1.055, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
                    ha="left", va="bottom")

        inset = axes[0].inset_axes([.49, .075, .48, .40])
        draw(inset, rank[rank.coordinate >= 100], 355, small=True)
        inset.set(xlim=(85, 600), ylim=(97.2, 98.25))
        inset.set_title(r"$K\geq100$: zoom", fontsize=7.5, pad=3)
        inset.set_yticks([97.4, 97.8, 98.2])
        inset.tick_params(labelsize=7, length=2, pad=2)
        inset.xaxis.set_major_locator(FixedLocator([100, 200, 500]))
        inset.xaxis.set_major_formatter(FixedFormatter(["100", "200", "500"]))
        inset.xaxis.set_minor_locator(NullLocator())
        for spine in inset.spines.values():
            spine.set_color("#7a7a7a")
            spine.set_linewidth(.55)

        mean = axes[0].errorbar([], [], yerr=[], fmt="o", ls="-", color=BLUE, ms=3.2, lw=.9,
                                elinewidth=.7, capsize=2, capthick=.7, label="Mean " + chr(177) + " SD")
        handles = [mean,
                   Line2D([], [], ls=":", lw=.9, color=DARK, label="Min / max"),
                   Line2D([], [], ls="none", marker="o", ms=3.4, color=RED, label="Reference")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .995), ncol=3,
                   fontsize=8.8, frameon=False, handlelength=1.5, handletextpad=.55, columnspacing=1.6)
        fig.text(.985, .89, "10 runs per setting", ha="right", va="center", fontsize=8, color="#555555")
        return fig


def make_all(output=None):
    output = Path(output or HERE.parent / 'outputs/MNIST')
    output.mkdir(parents=True, exist_ok=True)
    results = tables(output)
    fig = rank_hidden_figure(results['rank_hidden'])
    for suffix in ['pdf', 'png']:
        fig.savefig(output / ('MNIST_rank_hidden.' + suffix), dpi=300)
    results['figure'] = fig
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    result = make_all(parser.parse_args().output)
    for name, frame in result.items():
        if name != 'figure':
            print(name + '\n' + frame.to_string(index=False) + '\n')
    plt.close('all')
