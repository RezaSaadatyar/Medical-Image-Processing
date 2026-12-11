"""Shared table, figure, and evidence outputs for the six audit stages."""
from functools import partial

import matplotlib.pyplot as plt
from IPython.display import display

from core.plot_style import save_figure
from trust_study import evidence_rows, reference_identity
from trust_training import selected_metrics


def save_table(name, table, *, output_dir, stage):
    table.to_csv(output_dir / f"{stage:02d}_{name}.csv", index=False)
    display(table.head(10))


def save_plot(name, figure, *, output_dir, stage):
    save_figure(figure, output_dir / f"{stage:02d}_{name}.png")
    plt.show()
    plt.close(figure)


def export_evidence(table, task, metric, direction, limitation,
                    dataset="synthetic-reference-v1", reference="known generated target",
                    unit="synthetic subject", split="test", *, revision, stage, get_reference):
    result = evidence_rows(
        table, task=task, metric=metric, dataset=dataset, reference=reference,
        revision=revision, stage=stage, unit=unit, direction=direction,
        limitation=limitation, split=split,
    )
    if dataset == "synthetic-reference-v1":
        benchmark = get_reference()
        result["reference_revision"] = str(benchmark["revision"])
        result["reference_identity"] = reference_identity(benchmark)
    else:
        result["reference_revision"] = "independent synthetic branch"
        result["reference_identity"] = "independent synthetic branch"
    return result


def reporting_callbacks(output_dir, stage, revision, get_reference):
    return (
        partial(save_table, output_dir=output_dir, stage=stage),
        partial(save_plot, output_dir=output_dir, stage=stage),
        partial(export_evidence, stage=stage, revision=revision, get_reference=get_reference),
    )


def evaluation_scores(p, y, required=(), *, names):
    metrics = tuple(dict.fromkeys((*required, *names)))
    return dict(n=len(y), **selected_metrics(p, y, metrics))
