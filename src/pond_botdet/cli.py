from __future__ import annotations

from pathlib import Path
from typing import Optional

import json
import typer
from rich import print

from .pipeline import run_pipeline
from .data.generate_synthetic import generate_synthetic_dataset
from .evaluation.metrics import evaluate_from_paths


app = typer.Typer(add_completion=False)


@app.command("generate-synthetic")
def generate_synthetic(
    out_dir: str = typer.Option("data/sample", help="Output directory for CSVs"),
    num_accounts: int = typer.Option(1000, help="Total accounts to simulate"),
    bot_ratio: float = typer.Option(0.2, help="Fraction of bots"),
    avg_interactions_per_account: float = typer.Option(30.0, help="Avg interactions per account"),
    random_state: int = typer.Option(42, help="Random seed"),
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accounts, interactions = generate_synthetic_dataset(
        num_accounts=num_accounts,
        bot_ratio=bot_ratio,
        avg_interactions_per_account=avg_interactions_per_account,
        random_state=random_state,
    )
    accounts.to_csv(out / "accounts.csv", index=False)
    interactions.to_csv(out / "interactions.csv", index=False)
    print(f"[green]Wrote synthetic dataset to {out.resolve()}[/green]")


@app.command("run")
def run(
    data_dir: str = typer.Option("data/sample", help="Directory containing accounts.csv and interactions.csv"),
    model: str = typer.Option("ml", help="Model to use: heuristic|ml|graph"),
    report: Optional[str] = typer.Option(None, help="Path to write JSON metrics report"),
):
    result = run_pipeline(data_dir=data_dir, model=model, report_path=report)
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    preds_path = out_dir / "preds.csv"
    result.predictions.to_csv(preds_path, index=False)
    print(f"[green]Saved predictions to {preds_path}[/green]")
    if result.metrics is not None:
        print("[bold]Metrics:[/bold]")
        print(json.dumps(result.metrics, indent=2))


@app.command("evaluate")
def evaluate(
    predictions: str = typer.Option("out/preds.csv", help="CSV with columns account_id, score"),
    labels: str = typer.Option("data/sample/accounts.csv", help="accounts.csv including label column"),
    report: Optional[str] = typer.Option(None, help="Path to write JSON metrics report"),
):
    metrics = evaluate_from_paths(predictions, labels)
    if report:
        report_out = Path(report)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[green]Saved report to {report_out}[/green]")
    print("[bold]Metrics:[/bold]")
    print(json.dumps(metrics, indent=2))


def main():
    app()


if __name__ == "__main__":
    main()


