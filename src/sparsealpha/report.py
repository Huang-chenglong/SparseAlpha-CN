from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def write_report(
    output_directory: str | Path,
    predictions: pd.DataFrame,
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    diagnostics: pd.DataFrame,
    summary: pd.DataFrame,
    model_metadata: dict[str, Any],
) -> None:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    returns.to_csv(output / "monthly_returns.csv", index=False)
    weights.to_csv(output / "weights.csv", index=False)
    diagnostics.to_csv(output / "optimizer_diagnostics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "model_metadata.json").write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(10, 5.5))
    for strategy, group in returns.groupby("strategy"):
        ordered = group.sort_values("date")
        equity = (1.0 + ordered["portfolio_return"]).cumprod()
        axis.plot(ordered["date"], equity, label=strategy)
    benchmark = returns[returns["strategy"] == returns["strategy"].iloc[0]].sort_values("date")
    axis.plot(
        benchmark["date"],
        (1.0 + benchmark["benchmark_return"]).cumprod(),
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="equal_weight_benchmark",
    )
    data_label = "synthetic demo" if model_metadata.get("synthetic_data") else "external historical data"
    axis.set_title(f"Out-of-sample equity curves ({data_label})")
    axis.set_ylabel("Growth of 1.0")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output / "equity_curves.png", dpi=180)
    plt.close(figure)

    summary_html = summary.to_html(index=False, float_format=lambda value: f"{value:.4f}")
    metadata_html = json.dumps(model_metadata, ensure_ascii=False, indent=2)
    data_notice = (
        "The bundled run uses synthetic data. It is an engineering smoke test and must not be "
        "interpreted as evidence of investment performance."
        if model_metadata.get("synthetic_data")
        else "This run uses external historical data. Results remain a research backtest and are not investment advice."
    )
    decision_notice = (
        f"Deployment decision: <strong>{model_metadata.get('deployment_decision', 'NOT_EVALUATED')}</strong>. "
        f"{model_metadata.get('deployment_reason', '')}"
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>SparseAlpha-CN report</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:40px auto;line-height:1.5}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:8px;text-align:right}}
th{{background:#f4f4f4}}img{{max-width:100%}}.note{{background:#fff4d6;padding:12px}}</style></head><body>
<h1>SparseAlpha-CN experiment report</h1>
<p class="note"><strong>Data notice:</strong> {data_notice}</p>
<p class="note">{decision_notice}</p>
<h2>Out-of-sample summary</h2>{summary_html}
<h2>Equity curves</h2><img src="equity_curves.png" alt="equity curves">
<h2>Model metadata</h2><pre>{metadata_html}</pre>
</body></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")
