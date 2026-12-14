import numpy as np
import pandas as pd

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


def _make_sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    fs = 500.0
    n = 3000
    t = np.arange(n) / fs
    burst = np.exp(-0.5 * ((t - 3.0) / 0.8) ** 2)

    emg = 20000.0 + 180.0 * np.sin(2 * np.pi * 50.0 * t) + 20.0 * rng.normal(size=n)
    emg[1000] = 24000.0  # contact spike

    ang = 30.0 + 40.0 * burst + rng.normal(0, 1.5, size=n)
    ang[0:200] = np.nan
    ang[1500:1700] = np.nan

    return pd.DataFrame({"time_s": t, "emg_ch1": emg, "index_PIP": ang})


def test_discovery_and_emg_cleaning():
    df = _make_sample_df()
    assert estimate_fs(df) == 500.0
    emg_cols, kin_cols = detect_modalities(df)
    assert emg_cols == ["emg_ch1"]
    assert kin_cols == ["index_PIP"]

    assert measure_50hz_hum_pct(df["emg_ch1"].to_numpy(), 500.0) > 50.0
    cleaned = apply_emg_filter(df, emg_cols, 500.0, "emg_bandpass_notch")
    assert abs(cleaned["emg_ch1"].mean()) < 1.0
    assert measure_50hz_hum_pct(cleaned["emg_ch1"].to_numpy(), 500.0) < 5.0


def test_spike_kinematics_and_segmentation():
    df = _make_sample_df()
    df = apply_emg_filter(df, ["emg_ch1"], 500.0, "emg_bandpass_notch")
    df = apply_spike_removal(df, ["emg_ch1"], max_uv=1500.0)
    assert df["emg_ch1"].abs().max() <= 1500.0

    jitter_before = float(np.nanstd(np.diff(df["index_PIP"].dropna().to_numpy())))
    df = apply_kinematics_smooth(df, ["index_PIP"], 500.0, cutoff_hz=6.0)
    jitter_after = float(np.nanstd(np.diff(df["index_PIP"].dropna().to_numpy())))
    assert jitter_after < jitter_before * 0.2

    df = apply_missing_handling(df, "drop_na_and_segment")
    assert int(df.isna().sum().sum()) == 0
    assert df["segment_id"].nunique() >= 2


def test_offline_advisor_fallback():
    source, text = explain_issue("biosignal_noise", "DC=20000 uV", model_name=None)
    assert "Advisor" in source
    assert len(text) > 20