import os

from pydantic_ai import Agent

OFFLINE_EXPLANATIONS: dict[str, str] = {
    "biosignal_noise": (
        "Why it matters: Raw DC offsets (thousands of uV) saturate neural network inputs, and "
        "50 Hz wall-power hum can account for >80% of variance—causing models to learn mains "
        "noise instead of muscle activation. Zero-phase 20-240 Hz bandpass + 50 Hz harmonic "
        "notches remove drift and hum without shifting EMG-to-motion timestamps."
    ),
    "emg_spikes": (
        "Why it matters: Brief electrode contact-loss spikes (>1,500 uV) distort channel "
        "standardization (mean/std or min-max scaling), squashing real muscle bursts near zero. "
        "Dropping spike rows protects downstream feature scaling and gradient stability."
    ),
    "kinematics_jitter": (
        "Why it matters: Optical hand/pose trackers (e.g., 30 Hz MediaPipe) introduce high-frequency "
        "landmark jitter that inflates joint velocity and acceleration derivatives. A zero-phase "
        "6 Hz low-pass filter applied strictly inside continuous non-NaN runs removes camera jitter "
        "while preserving human voluntary finger motion (<5 Hz)."
    ),
    "missing_frames": (
        "Why it matters: Linearly interpolating across long camera occlusions invents fake joint "
        "trajectories that contradict real EMG activity. Dropping NaN rows and tagging continuous "
        "segment_id boundaries ensures sliding ML windows never span across a missing-data gap."
    ),
}


def resolve_model_name(explicit_model: str | None = None) -> str | None:
    """Pick an LLM model string from --model or environment variables, else None (offline)."""
    if explicit_model:
        return explicit_model
    if os.getenv("PYDANTIC_AI_MODEL"):
        return os.getenv("PYDANTIC_AI_MODEL")
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "google:gemini-2.5-flash"
    if os.getenv("OPENAI_API_KEY"):
        return "openai:gpt-4o-mini"
    return None


def explain_issue(issue_key: str, metrics_summary: str, model_name: str | None = None) -> tuple[str, str]:
    """Return (source_label, explanation_text) using Pydantic AI if configured, else offline rules."""
    chosen_model = resolve_model_name(model_name)
    if chosen_model:
        try:
            agent = Agent(
                chosen_model,
                instructions=(
                    "You are a concise biomedical signal-processing and ML advisor. "
                    "In 3-4 plain-English sentences, explain why this sensor data issue hurts "
                    "downstream ML models and what trade-off the user should consider."
                ),
            )
            prompt = f"Issue: {issue_key}\nObserved metrics: {metrics_summary}"
            result = agent.run_sync(prompt)
            return f"AI Advisor ({chosen_model})", str(result.output).strip()
        except Exception as exc:
            fallback = OFFLINE_EXPLANATIONS.get(issue_key, "No explanation available.")
            return f"Offline Scientific Advisor (AI fallback: {type(exc).__name__})", fallback

    return "Offline Scientific Advisor (set GEMINI_API_KEY for live AI)", OFFLINE_EXPLANATIONS.get(
        issue_key, "No explanation available."
    )