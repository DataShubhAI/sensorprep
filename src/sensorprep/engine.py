import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch


def estimate_fs(df: pd.DataFrame, default_fs: float = 500.0) -> float:
    """Estimate sampling frequency from time_s column."""
    if "time_s" in df.columns and len(df) > 2:
        dt = float(np.median(np.diff(df["time_s"].to_numpy(dtype=float))))
        if dt > 0:
            return round(1.0 / dt, 1)
    return default_fs


def detect_modalities(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Auto-detect biosignal (EMG/EEG) columns and kinematic angle columns."""
    meta = {"time_s", "object_id", "grasp_category", "trial_id", "rep", "segment_id"}
    emg_cols = [c for c in df.columns if c.lower().startswith(("emg", "eeg"))]
    kin_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in meta and c not in emg_cols
    ]
    return emg_cols, kin_cols


def measure_50hz_hum_pct(signal: np.ndarray, fs: float) -> float:
    """Return % of signal power concentrated around 50 Hz mains hum."""
    sig = signal[~np.isnan(signal)]
    if len(sig) < 64 or fs <= 110.0:
        return 0.0
    sig = sig - np.mean(sig)
    freqs, psd = welch(sig, fs=fs, nperseg=min(1024, len(sig)))
    band = (freqs >= 10.0) & (freqs <= min(240.0, fs / 2.0 - 1.0))
    hum = (freqs >= 48.0) & (freqs <= 52.0)
    total_p = float(np.trapezoid(psd[band], freqs[band]))
    hum_p = float(np.trapezoid(psd[hum], freqs[hum]))
    return (100.0 * hum_p / total_p) if total_p > 0 else 0.0


def apply_emg_filter(df: pd.DataFrame, emg_cols: list[str], fs: float, mode: str) -> pd.DataFrame:
    """Apply zero-phase DC removal, optional bandpass (20-240 Hz), and 50 Hz harmonic notches."""
    out = df.copy()
    if mode == "emg_bandpass_notch":
        high = min(240.0, fs / 2.0 - 1.0)
        sos = butter(4, (20.0, high), btype="bandpass", fs=fs, output="sos")
        for col in emg_cols:
            x = out[col].to_numpy(dtype=float)
            x = x - np.nanmean(x)
            x = sosfiltfilt(sos, x)
            for f0 in (50.0, 100.0, 150.0, 200.0):
                if f0 < fs / 2.0:
                    b, a = iirnotch(f0, Q=30.0, fs=fs)
                    x = filtfilt(b, a, x)
            out[col] = x
    elif mode == "emg_dc_removal":
        for col in emg_cols:
            out[col] = out[col] - out[col].mean()
    return out


def apply_spike_removal(df: pd.DataFrame, emg_cols: list[str], max_uv: float = 1500.0) -> pd.DataFrame:
    """Drop rows where any EMG channel exceeds +/- max_uv contact-loss threshold."""
    mask = df[emg_cols].abs().max(axis=1) <= max_uv
    return df[mask].copy()


def apply_kinematics_smooth(df: pd.DataFrame, kin_cols: list[str], fs: float, cutoff_hz: float = 6.0) -> pd.DataFrame:
    """Apply zero-phase 6 Hz low-pass filter strictly inside continuous non-NaN segments."""
    out = df.copy()
    if not kin_cols or cutoff_hz >= fs / 2.0:
        return out
    sos = butter(4, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    for col in kin_cols:
        arr = out[col].to_numpy(dtype=float, copy=True)
        valid = ~np.isnan(arr)
        # Find continuous non-NaN runs so filter never smears across occlusions
        padded = np.concatenate(([False], valid, [False]))
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        for s, e in zip(starts, ends):
            if (e - s) >= 30:
                arr[s:e] = sosfiltfilt(sos, arr[s:e])
        out[col] = arr
    return out


def apply_missing_handling(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Drop NaN rows and tag gap-safe segment_id, or linearly interpolate."""
    out = df.copy()
    if mode == "drop_na_and_segment":
        out = out.dropna().copy()
        idx_gap = out.index.to_series().diff().fillna(1) > 1
        out["segment_id"] = idx_gap.cumsum().astype(int) + 1
    elif mode == "linear_interpolate":
        num_cols = out.select_dtypes(include="number").columns
        out[num_cols] = out[num_cols].interpolate(limit_direction="both")
        out["segment_id"] = 1
    return out