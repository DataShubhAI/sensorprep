# sensorprep

**Interactive, human-in-the-loop (HITL) preprocessing for multimodal time-series and biosignal datasets.**

`sensorprep` audits raw sensor recordings (sEMG, EEG, IMU, optical kinematics), flags physics-aware signal issues, lets you review and approve every fix interactively in the terminal, and compiles your decisions into a deterministic, reproducible pipeline.

## Why sensorprep?

- **Deterministic math, optional AI guidance:** Signal auditing and filtering run locally via SciPy/NumPy/Pandas. Ask the built-in Scientific Advisor *"Why does this matter?"* on any round—works offline by default or live with Gemini/OpenAI via `pydantic-ai`.
- **Multimodal sensor guardrails:** Automatically detects sampling rate (`fs`), DC offsets, 50 Hz mains hum, electrode contact spikes (`> 1,500 uV`), kinematic jitter, and camera occlusions.
- **ML-ready, gap-safe outputs:** Tags continuous `segment_id` runs so sliding ML windows never cross missing-data gaps or spike cuts.
- **Zero-lock-in reproducibility:** Every interactive run outputs 4 artifacts:
  1. `*_clean.parquet` — ML-ready cleaned dataset (`0` NaNs)
  2. `recipe.yaml` — Machine-readable log of every approved decision and Before/After metric
  3. `reproduce.py` — Standalone Python script to replay the pipeline deterministically with zero AI or prompts
  4. `audit_report.html` — Self-contained visual report with embedded Before/After PSD verification plots

## Quickstart

Try the built-in noisy EMG + kinematics demo in 30 seconds (no dataset needed):

```bash
uvx sensorprep demo
```

Or install via `pip` and run on your own CSV file:

```bash
pip install sensorprep
sensorprep run path/to/recording.csv
```

Enable live AI explanations (optional):

```bash
GEMINI_API_KEY="your-api-key" sensorprep demo
```

## Development

```bash
git clone [https://github.com/DataShubhAI/sensorprep.git](https://github.com/DataShubhAI/sensorprep.git)
cd sensorprep
uv sync
uv run pytest
uv run ruff check .
```

## License

MIT