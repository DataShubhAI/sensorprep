from pathlib import Path

import numpy as np
import pandas as pd
import questionary
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

app = typer.Typer(help="Interactive human-in-the-loop preprocessor for multimodal sensor data.")
console = Console()


def _detect_50hz_ratio(signal: np.ndarray, fs: float) -> float:
    """Return % of signal power concentrated around 50 Hz mains hum."""
    sig = signal - np.nanmean(signal)
    freqs, psd = welch(sig, fs=fs, nperseg=min(1024, len(sig)))
    band = (freqs >= 10.0) & (freqs <= min(240.0, fs / 2.0 - 1.0))
    hum = (freqs >= 48.0) & (freqs <= 52.0)
    total_p = float(np.trapezoid(psd[band], freqs[band])) if hasattr(np, "trapezoid") else float(np.trapz(psd[band], freqs[band]))
    hum_p = float(np.trapezoid(psd[hum], freqs[hum])) if hasattr(np, "trapezoid") else float(np.trapz(psd[hum], freqs[hum]))
    return (100.0 * hum_p / total_p) if total_p > 0 else 0.0


def _interactive_loop(csv_path: Path, out_dir: Path) -> None:
    console.print(Panel.fit(f"[bold cyan]SensorPrep HITL Audit[/bold cyan]\nFile: {csv_path.name}"))
    df = pd.read_csv(csv_path)
    df_clean = df.copy()
    recipe_steps: list[dict] = []

    # Detect sampling rate from time_s if present
    fs = 500.0
    if "time_s" in df_clean.columns and len(df_clean) > 2:
        dt = float(np.median(np.diff(df_clean["time_s"].to_numpy(dtype=float))))
        if dt > 0:
            fs = round(1.0 / dt, 1)

    emg_cols = [c for c in df_clean.columns if c.lower().startswith("emg")]
    console.print(f"Loaded [bold]{len(df_clean):,}[/bold] rows x [bold]{df_clean.shape[1]}[/bold] columns (estimated fs = [bold]{fs} Hz[/bold])\n")

    # ── ROUND 1: Biosignal DC Offset & 50 Hz Powerline Hum ──
    if emg_cols and fs > 110.0:
        dc_before = float(np.mean([abs(df_clean[c].mean()) for c in emg_cols]))
        hum_before = float(np.mean([_detect_50hz_ratio(df_clean[c].to_numpy(dtype=float), fs) for c in emg_cols]))

        if dc_before > 50.0 or hum_before > 10.0:
            console.print(
                f"[bold yellow]Issue 1 (Biosignal Noise):[/bold yellow] "
                f"Mean DC offset = [bold]{dc_before:,.1f} uV[/bold], "
                f"50 Hz powerline hum = [bold]{hum_before:.1f}%[/bold] of signal power.\n"
            )
            choice = questionary.select(
                "How should we clean the EMG channels?",
                choices=[
                    "A. DC removal + 20-240 Hz bandpass + 50/100/150/200 Hz notch (Recommended)",
                    "B. DC removal only (keep raw frequency spectrum)",
                    "C. Skip biosignal filtering",
                ],
            ).ask()
            if choice is None:
                raise typer.Exit()

            if choice.startswith("A"):
                sos = butter(4, (20.0, min(240.0, fs / 2.0 - 1.0)), btype="bandpass", fs=fs, output="sos")
                for col in emg_cols:
                    x = df_clean[col].to_numpy(dtype=float)
                    x = x - np.nanmean(x)
                    x = sosfiltfilt(sos, x)
                    for f0 in (50.0, 100.0, 150.0, 200.0):
                        if f0 < fs / 2.0:
                            b, a = iirnotch(f0, Q=30.0, fs=fs)
                            x = filtfilt(b, a, x)
                    df_clean[col] = x
                action = "emg_bandpass_notch"
            elif choice.startswith("B"):
                for col in emg_cols:
                    df_clean[col] = df_clean[col] - df_clean[col].mean()
                action = "emg_dc_removal"
            else:
                action = "skipped"

            dc_after = float(np.mean([abs(df_clean[c].mean()) for c in emg_cols]))
            hum_after = float(np.mean([_detect_50hz_ratio(df_clean[c].to_numpy(dtype=float), fs) for c in emg_cols]))

            t1 = Table(title="Round 1 Result: Biosignal Cleaning")
            t1.add_column("Metric")
            t1.add_column("Before")
            t1.add_column("After")
            t1.add_row("Mean DC Offset (uV)", f"{dc_before:,.1f}", f"{dc_after:,.2f}")
            t1.add_row("50 Hz Hum Power (%)", f"{hum_before:.1f}%", f"{hum_after:.2f}%")
            console.print(t1)
            console.print()

            recipe_steps.append({
                "round": 1,
                "issue": "biosignal_noise",
                "action": action,
                "before": {"dc_uv": round(dc_before, 2), "hum_50hz_pct": round(hum_before, 2)},
                "after": {"dc_uv": round(dc_after, 2), "hum_50hz_pct": round(hum_after, 2)},
            })

    # ── ROUND 2: Missing Values (Occlusions / NaNs) ──
    n_nan_before = int(df_clean.isna().sum().sum())
    if n_nan_before > 0:
        rows_with_nan = int(df_clean.isna().any(axis=1).sum())
        console.print(
            f"[bold yellow]Issue 2 (Missing Sensor Frames):[/bold yellow] "
            f"[bold]{n_nan_before:,}[/bold] NaN cells across [bold]{rows_with_nan:,}[/bold] rows "
            f"({100.0 * rows_with_nan / len(df_clean):.1f}% of dataset).\n"
        )
        choice = questionary.select(
            "How should we handle missing sensor frames?",
            choices=[
                "A. Drop rows with NaNs & tag gap-safe segment_id (Recommended for ML windowing)",
                "B. Linearly interpolate short gaps (Warning: invents values across long occlusions)",
                "C. Skip missing-value handling",
            ],
        ).ask()
        if choice is None:
            raise typer.Exit()

        rows_before = len(df_clean)
        if choice.startswith("A"):
            df_clean = df_clean.dropna().copy()
            # Tag continuous segments so ML windows never cross a gap
            idx_gap = df_clean.index.to_series().diff().fillna(1) > 1
            df_clean["segment_id"] = idx_gap.cumsum().astype(int) + 1
            action = "drop_na_and_segment"
        elif choice.startswith("B"):
            num_cols = df_clean.select_dtypes(include="number").columns
            df_clean[num_cols] = df_clean[num_cols].interpolate(limit_direction="both")
            df_clean["segment_id"] = 1
            action = "linear_interpolate"
        else:
            action = "skipped"

        n_nan_after = int(df_clean.isna().sum().sum())
        t2 = Table(title="Round 2 Result: Missing Values")
        t2.add_column("Metric")
        t2.add_column("Before")
        t2.add_column("After")
        t2.add_row("Total Rows", f"{rows_before:,}", f"{len(df_clean):,}")
        t2.add_row("Missing (NaN) Cells", f"{n_nan_before:,}", f"{n_nan_after:,}")
        if "segment_id" in df_clean.columns:
            t2.add_row("Continuous Segments", "1 (unsafe)", str(int(df_clean["segment_id"].nunique())))
        console.print(t2)
        console.print()

        recipe_steps.append({
            "round": 2,
            "issue": "missing_frames",
            "action": action,
            "before": {"rows": rows_before, "nan_cells": n_nan_before},
            "after": {"rows": len(df_clean), "nan_cells": n_nan_after},
        })

    # ── EXPORT CLEAN PARQUET + REPRODUCIBLE RECIPE ──
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{csv_path.stem}_clean.parquet"
    recipe_path = out_dir / "recipe.yaml"

    df_clean.to_parquet(parquet_path, index=False)
    with open(recipe_path, "w") as f:
        yaml.safe_dump({"input_file": str(csv_path), "fs_hz": fs, "steps": recipe_steps}, f, sort_keys=False)

    console.print(
        Panel.fit(
            f"[bold green]All Done![/bold green]\n"
            f"Clean Parquet : {parquet_path}\n"
            f"Audit Recipe  : {recipe_path}"
        )
    )


@app.command()
def run(
    csv_path: Path = typer.Argument(..., help="Path to a raw sensor CSV file."),
    out_dir: Path = typer.Option(Path("sensorprep_output"), help="Folder for cleaned outputs."),
):
    """Run the interactive SensorPrep wizard on your own CSV file."""
    if not csv_path.exists():
        console.print(f"[bold red]File not found:[/bold red] {csv_path}")
        raise typer.Exit(code=1)
    _interactive_loop(csv_path, out_dir)


@app.command()
def demo(out_dir: Path = typer.Option(Path("sensorprep_output"), help="Folder for demo outputs.")):
    """Generate a realistic noisy EMG + kinematics sample file and run the interactive wizard."""
    rng = np.random.default_rng(42)
    fs = 500.0
    n = int(6.0 * fs)
    t = np.arange(n) / fs

    # Synthetic EMG with large DC offset + strong 50 Hz hum + muscle burst
    burst = np.exp(-0.5 * ((t - 3.0) / 0.8) ** 2)
    emg1 = 25000.0 + 180.0 * np.sin(2 * np.pi * 50.0 * t) + (15.0 + 45.0 * burst) * rng.normal(size=n)
    emg2 = -18000.0 + 140.0 * np.sin(2 * np.pi * 50.0 * t) + (12.0 + 35.0 * burst) * rng.normal(size=n)

    # Synthetic finger joint angles with two camera occlusion gaps (NaNs)
    idx_pip = 20.0 + 60.0 * burst + rng.normal(0, 0.5, size=n)
    mid_pip = 25.0 + 65.0 * burst + rng.normal(0, 0.5, size=n)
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
    _interactive_loop(demo_csv, out_dir)