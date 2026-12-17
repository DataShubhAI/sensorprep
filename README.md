# sensorprep

[![PyPI](https://img.shields.io/pypi/v/sensorprep)](https://pypi.org/project/sensorprep/)
[![CI](https://github.com/DataShubhAI/sensorprep/actions/workflows/ci.yml/badge.svg)](https://github.com/DataShubhAI/sensorprep/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/sensorprep/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Interactive, human-in-the-loop (HITL) preprocessing CLI for multimodal time-series and biosignal datasets.**

`sensorprep` audits raw sensor recordings (sEMG, EEG, IMU, optical kinematics), surfaces physics-aware signal issues one round at a time, lets you inspect and approve every decision in the terminal, and compiles your approved pipeline into deterministic, reproducible code.

<!-- VISUAL 1: Terminal Demo GIF or Screenshot
     Save a 30s recording or screenshot of `sensorprep demo` as `docs/demo.gif` (or `docs/demo.png`)
     and uncomment the line below. -->
 ![SensorPrep Interactive CLI Demo](docs/demo.gif)

---

## Why sensorprep?

Generic CSV cleaners do not understand sampling rates, wall-power hum, electrode spikes, or sliding-window boundaries. Black-box AI scripts break research reproducibility. `sensorprep` separates deterministic signal processing from optional AI guidance:

* **Deterministic math, zero hallucinations:** Auditing and filtering run locally via SciPy, NumPy, and Pandas—your raw recordings never leave your machine.
* **Approve every step with Before/After metrics:** Review exact numeric trade-offs (DC offset, 50 Hz hum %, spike peaks, step jitter, NaN retention) before anything is modified.
* **Built-in Scientific Advisor:** Select `? Ask Advisor: Why does this matter?` on any round to understand the signal-processing and ML impact. Works **offline by default**, or live with Gemini/OpenAI via `pydantic-ai`.
* **Reproducible by design:** Every interactive session compiles into a standalone `reproduce.py` script and `recipe.yaml` that teammates or reviewers can replay deterministically without prompts or API keys.

---

## Quickstart

> Requires **Python 3.11+**.

### Try the 30-second built-in demo (no dataset required)

Generates a synthetic noisy EMG + kinematics recording (with DC drift, 50 Hz hum, an electrode contact spike, angle jitter, and camera occlusions) and launches the interactive wizard:

```bash
uvx --python 3.11 sensorprep demo
```

### Install and run on your own CSV

```bash
pip install sensorprep
sensorprep run path/to/recording.csv
```

*(Or install as an isolated global CLI with `uv`: `uv tool install --python 3.11 sensorprep`)*

### Enable live AI explanations (optional)

Set a Gemini or OpenAI API key—or pass any `pydantic-ai` model string with `--model`:

```bash
GEMINI_API_KEY="your-api-key" sensorprep demo
# or
sensorprep run path/to/recording.csv --model google:gemini-2.5-flash
```

---

## What It Audits & Fixes

| Round | Issue Detected | Deterministic Fixes & Guardrails |
| :--- | :--- | :--- |
| **1. Biosignal Noise** | High DC offset & 50 Hz mains powerline hum (via Welch PSD) | Zero-phase 20–240 Hz Butterworth bandpass + 50/100/150/200 Hz harmonic notches (`Q=30`), or DC removal only |
| **2. Contact Spikes** | Extreme electrode contact-loss artifacts (`> ±1,500 µV`) | Drop spike rows to protect downstream ML channel normalization |
| **3. Kinematics Jitter** | High-frequency landmark noise in joint angles | Zero-phase 6 Hz low-pass filter applied strictly inside continuous non-NaN runs |
| **4. Missing Frames** | Camera occlusions & NaN gaps | Drop NaN rows and tag gap-safe `segment_id` runs so ML windows never cross gaps (warns before linear interpolation) |

---

## Generated Outputs

Every run writes four self-contained artifacts to `sensorprep_output/` (customizable via `--out-dir`):

1. **`<name>_clean.parquet`** — ML-ready cleaned dataset with gap-safe `segment_id` tags and `0` unexpected NaNs.
2. **`recipe.yaml`** — Structured audit trail of every approved action and Before/After metric.
3. **`reproduce.py`** — Standalone deterministic script to replay `recipe.yaml` with zero CLI prompts or LLM calls.
4. **`audit_report.html`** — Shareable HTML report with summary tables and embedded Before/After Power Spectral Density (PSD) verification plots.

<!-- VISUAL 2: Audit Report Screenshot
     Save a screenshot of `sensorprep_output/audit_report.html` (showing the Before/After table & PSD plot)
     as `docs/audit_report.png` and uncomment the line below. -->
![SensorPrep HTML Audit Report](docs/audit_report.png)

---

## Roadmap (`v0.2.0`)

* [ ] Lightweight core install with optional AI extra (`pip install "sensorprep[ai]"`) and relaxed dependency bounds
* [ ] Batch multi-session folder replay (`sensorprep apply recipe.yaml ./raw_data/`)
* [ ] Interactive column mapping for arbitrary CSV/BIDS schemas
* [ ] Additional multimodal guardrails: circular `±180°` angle wrap-around, cross-modal sync lag checks, and cross-session drift warnings

---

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
