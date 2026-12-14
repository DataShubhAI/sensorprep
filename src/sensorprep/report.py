import base64
import io
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from jinja2 import Template
from scipy.signal import welch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _psd_plot_b64(raw_df: pd.DataFrame, clean_df: pd.DataFrame, emg_col: str, fs: float) -> str:
    """Render Before vs. After EMG Power Spectral Density chart as base64 PNG."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    r = raw_df[emg_col].dropna().to_numpy(dtype=float)
    c = clean_df[emg_col].dropna().to_numpy(dtype=float)
    r = r - np.mean(r)
    c = c - np.mean(c)

    f_r, p_r = welch(r, fs=fs, nperseg=min(1024, len(r)))
    f_c, p_c = welch(c, fs=fs, nperseg=min(1024, len(c)))

    ax.semilogy(f_r, p_r + 1e-12, label="Before (Raw)", color="#e74c3c", alpha=0.75)
    ax.semilogy(f_c, p_c + 1e-12, label="After (Cleaned)", color="#2ecc71", linewidth=1.6)
    ax.axvline(50.0, color="#888888", linestyle="--", linewidth=0.9, label="50 Hz Mains")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power Spectral Density (uV²/Hz)")
    ax.set_title(f"EMG Frequency Spectrum ({emg_col}): Before vs. After")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


HTML_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>SensorPrep Audit Report</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 920px; margin: 36px auto; padding: 0 20px; color: #1f2937; background: #f9fafb; }
    .card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .meta { color: #6b7280; font-size: 14px; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid #e5e7eb; }
    th { background: #f3f4f6; font-weight: 600; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dcfce7; color: #166534; }
    img { width: 100%; border-radius: 6px; margin-top: 8px; }
    code { background: #f3f4f6; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>SensorPrep — Data Preprocessing Audit Report</h1>
    <div class="meta">
      Input: <code>{{ input_file }}</code> &nbsp;|&nbsp;
      Sampling Rate: <b>{{ fs_hz }} Hz</b> &nbsp;|&nbsp;
      Rows: <b>{{ raw_rows }}</b> &rarr; <b>{{ clean_rows }}</b> ({{ retention_pct }}% kept) &nbsp;|&nbsp;
      Missing Cells After: <span class="badge">{{ nan_after }}</span>
    </div>
  </div>

  <div class="card">
    <h2>Approved Pipeline Steps (Before vs. After)</h2>
    <table>
      <thead>
        <tr><th>Round</th><th>Issue Detected</th><th>Approved Action</th><th>Before</th><th>After</th></tr>
      </thead>
      <tbody>
        {% for s in steps %}
        <tr>
          <td>{{ s.round }}</td>
          <td>{{ s.issue }}</td>
          <td><code>{{ s.action }}</code></td>
          <td>{{ s.before }}</td>
          <td>{{ s.after }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>

  {% if psd_b64 %}
  <div class="card">
    <h2>Biosignal Frequency Verification (PSD)</h2>
    <img src="data:image/png;base64,{{ psd_b64 }}" alt="PSD Before vs After" />
  </div>
  {% endif %}
</body>
</html>
""")


def write_html_report(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    emg_cols: list[str],
    fs: float,
    input_file: str,
    steps: list[dict],
    out_path: Path,
) -> None:
    psd_b64 = _psd_plot_b64(raw_df, clean_df, emg_cols[0], fs) if emg_cols and len(clean_df) > 64 else ""
    html = HTML_TEMPLATE.render(
        input_file=input_file,
        fs_hz=fs,
        raw_rows=f"{len(raw_df):,}",
        clean_rows=f"{len(clean_df):,}",
        retention_pct=round(100.0 * len(clean_df) / max(1, len(raw_df)), 1),
        nan_after=int(clean_df.isna().sum().sum()),
        steps=steps,
        psd_b64=psd_b64,
    )
    out_path.write_text(html, encoding="utf-8")


def write_reproduce_script(recipe_path: Path, out_path: Path) -> None:
    """Compile recipe.yaml into a standalone deterministic Python script."""
    script = f'''"""Auto-generated reproducible preprocessing script (no AI/CLI interaction needed)."""
from pathlib import Path
import pandas as pd
import yaml
from sensorprep.engine import (
    apply_emg_filter,
    apply_kinematics_smooth,
    apply_missing_handling,
    apply_spike_removal,
    detect_modalities,
    estimate_fs,
)

recipe = yaml.safe_load(Path("{recipe_path.name}").read_text())
df = pd.read_csv(recipe["input_file"])
fs = recipe.get("fs_hz") or estimate_fs(df)
emg_cols, kin_cols = detect_modalities(df)

for step in recipe["steps"]:
    act = step["action"]
    if act in ("emg_bandpass_notch", "emg_dc_removal"):
        df = apply_emg_filter(df, emg_cols, fs, act)
    elif act == "drop_emg_spikes":
        df = apply_spike_removal(df, emg_cols, max_uv=1500.0)
    elif act == "smooth_kinematics_6hz":
        df = apply_kinematics_smooth(df, kin_cols, fs, cutoff_hz=6.0)
    elif act in ("drop_na_and_segment", "linear_interpolate"):
        df = apply_missing_handling(df, act)

out_parquet = Path(recipe["output_parquet"]).name
df.to_parquet(out_parquet, index=False)
print(f"Reproduced cleanly: {{out_parquet}} ({{len(df):,}} rows, {{int(df.isna().sum().sum())}} NaNs)")
'''
    out_path.write_text(script, encoding="utf-8")