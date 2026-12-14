from pathlib import Path

import numpy as np
import pandas as pd
import questionary
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sensorprep.advisor import explain_issue
from sensorprep.engine import (
    apply_emg_filter,
    apply_kinematics_smooth,
    apply_missing_handling,
    apply_spike_removal,
    detect_modalities,
    estimate_fs,
    measure_50hz_hum_pct,
)
from sensorprep.report import write_html_report, write_reproduce_script

app = typer.Typer(help="Interactive human-in-the-loop preprocessor for multimodal sensor data.")
console = Console()


def _ask_with_advisor(
    question: str,
    choices: list[str],
    issue_key: str,
    metrics_summary: str,
    model_name: str | None,
) -> str:
    """Prompt user with choices plus an optional Advisor explanation loop."""
    ask_label = "? Ask Advisor: Why does this matter? (explains physics & ML impact)"
    while True:
        choice = questionary.select(question, choices=[*choices, ask_label]).ask()
        if choice is None:
            raise typer.Exit()
        if choice == ask_label:
            source, advice = explain_issue(issue_key, metrics_summary, model_name=model_name)
            console.print(Panel(advice, title=f"[bold magenta]{source}[/bold magenta]", border_style="magenta"))
            continue
        return choice


def _print_result_table(title: str, rows: list[tuple[str, str, str]]) -> None:
    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("Before")
    table.add_column("After")
    for metric, before, after in rows:
        table.add_row(metric, before, after)
    console.print(table)
    console.print()


def _interactive_loop(csv_path: Path, out_dir: Path, model_name: str | None = None) -> None:
    console.print(Panel.fit(f"[bold cyan]SensorPrep HITL Audit[/bold cyan]\nFile: {csv_path.name}"))
    raw_df = pd.read_csv(csv_path)
    df = raw_df.copy()

    fs = estimate_fs(df)
    emg_cols, kin_cols = detect_modalities(df)
    console.print(
        f"Loaded [bold]{len(df):,}[/bold] rows x [bold]{df.shape[1]}[/bold] cols | "
        f"fs = [bold]{fs} Hz[/bold] | EMG = [bold]{len(emg_cols)}[/bold] ch | "
        f"Kinematics = [bold]{len(kin_cols)}[/bold] ch\n"
    )

    steps: list[dict] = []
    round_num = 1

    # ── ROUND 1: Biosignal DC Offset & 50 Hz Hum ──
    if emg_cols and fs > 110.0:
        dc_before = float(np.mean([abs(df[c].mean()) for c in emg_cols]))
        hum_before = float(np.mean([measure_50hz_hum_pct(df[c].to_numpy(dtype=float), fs) for c in emg_cols]))
        if dc_before > 50.0 or hum_before > 10.0:
            summary = f"DC offset = {dc_before:,.1f} uV, 50 Hz hum = {hum_before:.1f}% power at fs={fs} Hz"
            console.print(f"[bold yellow]Issue {round_num} (Biosignal Noise):[/bold yellow] {summary}.\n")
            choice = _ask_with_advisor(
                "How should we clean the EMG channels?",
                [
                    "A. DC removal + 20-240 Hz bandpass + 50/100/150/200 Hz notch (Recommended)",
                    "B. DC removal only (keep raw frequency spectrum)",
                    "C. Skip biosignal filtering",
                ],
                "biosignal_noise",
                summary,
                model_name,
            )
            action = (
                "emg_bandpass_notch"
                if choice.startswith("A")
                else ("emg_dc_removal" if choice.startswith("B") else "skipped")
            )
            if action != "skipped":
                df = apply_emg_filter(df, emg_cols, fs, action)

            dc_after = float(np.mean([abs(df[c].mean()) for c in emg_cols]))
            hum_after = float(np.mean([measure_50hz_hum_pct(df[c].to_numpy(dtype=float), fs) for c in emg_cols]))
            _print_result_table(
                f"Round {round_num}: Biosignal Cleaning",
                [
                    ("Mean DC Offset (uV)", f"{dc_before:,.1f}", f"{dc_after:,.2f}"),
                    ("50 Hz Hum Power (%)", f"{hum_before:.1f}%", f"{hum_after:.2f}%"),
                ],
            )
            steps.append({
                "round": round_num,
                "issue": "Biosignal DC & 50 Hz Hum",
                "action": action,
                "before": f"DC={dc_before:,.1f} uV, 50Hz={hum_before:.1f}%",
                "after": f"DC={dc_after:,.2f} uV, 50Hz={hum_after:.2f}%",
            })
            round_num += 1

    # ── ROUND 2: EMG Contact-Loss Spikes (> 1,500 uV) ──
    if emg_cols:
        n_spikes = int((df[emg_cols].abs().max(axis=1) > 1500.0).sum())
        if n_spikes > 0:
            peak_before = float(df[emg_cols].abs().max().max())
            summary = f"{n_spikes:,} rows exceed +/-1,500 uV (max = {peak_before:,.1f} uV)"
            console.print(f"[bold yellow]Issue {round_num} (Electrode Contact Spikes):[/bold yellow] {summary}.\n")
            choice = _ask_with_advisor(
                "How should we handle extreme EMG spikes?",
                [
                    "A. Drop spike rows > 1,500 uV (Recommended — protects ML normalization)",
                    "B. Keep spike rows",
                ],
                "emg_spikes",
                summary,
                model_name,
            )
            action = "drop_emg_spikes" if choice.startswith("A") else "skipped"
            if action != "skipped":
                df = apply_spike_removal(df, emg_cols, max_uv=1500.0)

            peak_after = float(df[emg_cols].abs().max().max())
            remaining = int((df[emg_cols].abs().max(axis=1) > 1500.0).sum())
            _print_result_table(
                f"Round {round_num}: Spike Removal",
                [
                    ("Rows > 1,500 uV", f"{n_spikes:,}", f"{remaining:,}"),
                    ("Max Peak (uV)", f"{peak_before:,.1f}", f"{peak_after:,.1f}"),
                ],
            )
            steps.append({
                "round": round_num,
                "issue": "EMG Contact Spikes",
                "action": action,
                "before": f"{n_spikes:,} spikes (max {peak_before:,.1f} uV)",
                "after": f"max {peak_after:,.1f} uV",
            })
            round_num += 1

    # ── ROUND 3: Kinematics High-Frequency Jitter Smoothing ──
    if kin_cols and fs > 20.0:
        jitter_before = float(np.nanmean([np.nanstd(np.diff(df[c].dropna().to_numpy())) for c in kin_cols]))
        if jitter_before > 0.2:
            summary = f"Mean step jitter across {len(kin_cols)} angle channels = {jitter_before:.2f} deg/sample"
            console.print(f"[bold yellow]Issue {round_num} (Kinematics Jitter):[/bold yellow] {summary}.\n")
            choice = _ask_with_advisor(
                "Smooth kinematic joint angles?",
                [
                    "A. Zero-phase 6 Hz low-pass filter on continuous non-NaN segments (Recommended)",
                    "B. Skip kinematics smoothing",
                ],
                "kinematics_jitter",
                summary,
                model_name,
            )
            action = "smooth_kinematics_6hz" if choice.startswith("A") else "skipped"
            if action != "skipped":
                df = apply_kinematics_smooth(df, kin_cols, fs, cutoff_hz=6.0)

            jitter_after = float(np.nanmean([np.nanstd(np.diff(df[c].dropna().to_numpy())) for c in kin_cols]))
            _print_result_table(
                f"Round {round_num}: Kinematics Smoothing",
                [("Step Jitter (deg/sample)", f"{jitter_before:.3f}", f"{jitter_after:.3f}")],
            )
            steps.append({
                "round": round_num,
                "issue": "Kinematics Jitter",
                "action": action,
                "before": f"{jitter_before:.3f} deg/sample",
                "after": f"{jitter_after:.3f} deg/sample",
            })
            round_num += 1

    # ── ROUND 4: Missing Frames & Gap-Safe Segmentation ──
    n_nan_before = int(df.isna().sum().sum())
    if n_nan_before > 0:
        rows_before = len(df)
        rows_nan = int(df.isna().any(axis=1).sum())
        summary = f"{n_nan_before:,} NaNs across {rows_nan:,} rows ({100.0 * rows_nan / rows_before:.1f}%)"
        console.print(f"[bold yellow]Issue {round_num} (Missing Sensor Frames):[/bold yellow] {summary}.\n")
        choice = _ask_with_advisor(
            "How should we handle missing frames?",
            [
                "A. Drop NaN rows & assign gap-safe segment_id (Recommended — prevents ML window corruption)",
                "B. Linearly interpolate (Guardrail Warning: invents fake motion across long occlusions)",
                "C. Skip missing-value handling",
            ],
            "missing_frames",
            summary,
            model_name,
        )
        action = (
            "drop_na_and_segment"
            if choice.startswith("A")
            else ("linear_interpolate" if choice.startswith("B") else "skipped")
        )
        if action != "skipped":
            df = apply_missing_handling(df, action)

        rows_out = [
            ("Total Rows", f"{rows_before:,}", f"{len(df):,}"),
            ("Missing (NaN) Cells", f"{n_nan_before:,}", f"{int(df.isna().sum().sum()):,}"),
        ]
        if "segment_id" in df.columns:
            rows_out.append(("Gap-Safe Segments", "1 (unsafe)", str(int(df["segment_id"].nunique()))))
        _print_result_table(f"Round {round_num}: Missing Values & Segmentation", rows_out)
        steps.append({
            "round": round_num,
            "issue": "Missing Frames / Occlusions",
            "action": action,
            "before": f"{n_nan_before:,} NaNs ({rows_before:,} rows)",
            "after": f"{int(df.isna().sum().sum()):,} NaNs ({len(df):,} rows)",
        })

    # ── EXPORT ALL 4 ARTIFACTS ──
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{csv_path.stem}_clean.parquet"
    recipe_path = out_dir / "recipe.yaml"
    reproduce_path = out_dir / "reproduce.py"
    report_path = out_dir / "audit_report.html"

    df.to_parquet(parquet_path, index=False)
    recipe_data = {
        "input_file": str(csv_path.resolve()),
        "output_parquet": str(parquet_path.resolve()),
        "fs_hz": fs,
        "steps": steps,
    }
    recipe_path.write_text(yaml.safe_dump(recipe_data, sort_keys=False), encoding="utf-8")
    write_reproduce_script(recipe_path, reproduce_path)
    write_html_report(raw_df, df, emg_cols, fs, csv_path.name, steps, report_path)

    console.print(
        Panel.fit(
            f"[bold green]Pipeline Complete![/bold green]\n"
            f"Clean Parquet     : {parquet_path}\n"
            f"Audit Recipe      : {recipe_path}\n"
            f"Reproduce Script  : {reproduce_path}\n"
            f"Visual HTML Report: {report_path}"
        )
    )


@app.command()
def run(
    csv_path: Path = typer.Argument(..., help="Path to a raw sensor CSV file."),
    out_dir: Path = typer.Option(Path("sensorprep_output"), help="Folder for cleaned outputs."),
    model: str | None = typer.Option(None, help="Optional Pydantic AI model (e.g., google:gemini-2.5-flash)."),
):
    """Run the interactive SensorPrep wizard on your own CSV file."""
    if not csv_path.exists():
        console.print(f"[bold red]File not found:[/bold red] {csv_path}")
        raise typer.Exit(code=1)
    _interactive_loop(csv_path, out_dir, model_name=model)


@app.command()
def demo(
    out_dir: Path = typer.Option(Path("sensorprep_output"), help="Folder for demo outputs."),
    model: str | None = typer.Option(None, help="Optional Pydantic AI model (e.g., google:gemini-2.5-flash)."),
):
    """Generate a realistic noisy EMG + kinematics sample (with hum, spike, jitter, NaNs) and run the wizard."""
    rng = np.random.default_rng(42)
    fs = 500.0
    n = int(6.0 * fs)
    t = np.arange(n) / fs

    burst = np.exp(-0.5 * ((t - 3.0) / 0.8) ** 2)
    emg1 = 25000.0 + 180.0 * np.sin(2 * np.pi * 50.0 * t) + (15.0 + 45.0 * burst) * rng.normal(size=n)
    emg1[1200] = 28500.0  # Inject +3,500 uV electrode contact spike
    emg2 = -18000.0 + 140.0 * np.sin(2 * np.pi * 50.0 * t) + (12.0 + 35.0 * burst) * rng.normal(size=n)

    idx_pip = 20.0 + 60.0 * burst + rng.normal(0, 1.5, size=n)
    mid_pip = 25.0 + 65.0 * burst + rng.normal(0, 1.5, size=n)
    idx_pip[0:400] = np.nan
    mid_pip[0:400] = np.nan
    idx_pip[1400:1600] = np.nan
    mid_pip[1400:1600] = np.nan

    demo_csv = out_dir / "demo_raw_sensor.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "time_s": np.round(t, 6),
        "emg_ch1": np.round(emg1, 3),
        "emg_ch2": np.round(emg2, 3),
        "index_PIP": np.round(idx_pip, 3),
        "middle_PIP": np.round(mid_pip, 3),
    }).to_csv(demo_csv, index=False)

    console.print(f"[dim]Created synthetic noisy sensor file at {demo_csv}[/dim]\n")
    _interactive_loop(demo_csv, out_dir, model_name=model)