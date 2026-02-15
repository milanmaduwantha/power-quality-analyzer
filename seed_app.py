# seed_app.py
# Upgraded Streamlit UI: "Power Quality Analyzer" style for SEED-PQD 17-class Hybrid CNN
# Requirements (in your pqcnn env):
#   pip install streamlit tensorflow numpy pandas matplotlib
#
# Files required in SAME folder:
#   seedpqd_hybrid_model.keras
#   seedpqd_settings.json
#
# Run:
#   python -m streamlit run seed_app.py

import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from datetime import datetime

# -----------------------------
# Load model + settings
# -----------------------------
MODEL_PATH = "seedpqd_hybrid_model.keras"
SETTINGS_PATH = "seedpqd_settings.json"

model = tf.keras.models.load_model(MODEL_PATH)
with open(SETTINGS_PATH, "r") as f:
    settings = json.load(f)

Fs = int(settings.get("Fs", 5000))
N = int(settings.get("N", 100))
CLASS_NAMES = settings["class_names"]

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Power Quality Analyzer (SEED-PQD)", layout="wide")
st.title("⚡ Power Quality Analyzer — 17-Class Disturbance Recognition (Hybrid CNN)")
st.caption("Hybrid model uses **time-domain + FFT-domain** features. Upload a 100-sample waveform or use demo signals.")

# -----------------------------
# Sidebar controls (Analyzer menu)
# -----------------------------
st.sidebar.title("Analyzer Settings")
view_mode = st.sidebar.selectbox("View Mode", ["Dashboard", "Waveform Only", "Spectrum Only"], index=0)
noise_level = st.sidebar.slider("Add noise to input (std)", 0.0, 0.05, 0.00, 0.005)
show_topk = st.sidebar.checkbox("Show Top-5 probabilities", True)
show_harmonics = st.sidebar.checkbox("Show harmonic bars", True)
xlim_hz = st.sidebar.slider("Spectrum max frequency (Hz)", 200, 2500, 1000, 100)

st.sidebar.markdown("---")
st.sidebar.caption("Tip: If prediction seems wrong, set noise = 0.0 and upload a clean 100-sample row.")

# -----------------------------
# Helper functions
# -----------------------------
def ensure_1d_100_samples(arr: np.ndarray) -> np.ndarray:
    """Flatten input to 1D and ensure it has exactly N samples."""
    x = np.array(arr, dtype=np.float32).reshape(-1)
    return x

def add_noise(x: np.ndarray, std: float) -> np.ndarray:
    if std <= 0:
        return x
    return x + np.random.normal(0.0, std, size=x.shape).astype(np.float32)

def pq_metrics(x: np.ndarray):
    """Basic PQ metrics on scaled signal."""
    x = x.astype(np.float32)
    vrms = float(np.sqrt(np.mean(x**2)))
    vpeak = float(np.max(np.abs(x)))
    crest = float(vpeak / (vrms + 1e-12))
    mean = float(np.mean(x))
    std = float(np.std(x))
    return vrms, vpeak, crest, mean, std

def fft_spectrum(x: np.ndarray, Fs: int):
    """Return (freqs, magnitude) using rfft."""
    X = np.fft.rfft(x)
    mag = np.abs(X).astype(np.float32)
    freqs = np.fft.rfftfreq(len(x), d=1/Fs).astype(np.float32)
    return freqs, mag

def thd_estimate_bins(x: np.ndarray):
    """
    THD approx using bins for N=100, Fs=5000:
    freq resolution = Fs/N = 50 Hz
    Fundamental 50Hz => bin 1
    3rd 150Hz => bin 3
    5th 250Hz => bin 5
    """
    _, mag = fft_spectrum(x, Fs)
    V1 = float(mag[1]) + 1e-12
    V3 = float(mag[3]) if len(mag) > 3 else 0.0
    V5 = float(mag[5]) if len(mag) > 5 else 0.0
    thd = float(np.sqrt(V3**2 + V5**2) / V1)
    return thd, V1, V3, V5

def make_hybrid_inputs(x_100: np.ndarray):
    """Build inputs for hybrid model: time (1,N,1) and fft log-magnitude (1, Nfft, 1)."""
    x_time = x_100.astype(np.float32).reshape(1, N, 1)

    # FFT branch expects rfft bins: N=100 -> 51 bins
    X_fft = np.abs(np.fft.rfft(x_100.astype(np.float32))).astype(np.float32)
    X_fft = np.log1p(X_fft)  # log scale
    x_fft = X_fft.reshape(1, X_fft.shape[0], 1)  # (1, 51, 1)

    return x_time, x_fft

def predict_class(x_100: np.ndarray):
    x_time, x_fft = make_hybrid_inputs(x_100)
    probs = model.predict([x_time, x_fft], verbose=0)[0].astype(np.float32)
    pred_id = int(np.argmax(probs))
    conf = float(np.max(probs))
    return pred_id, conf, probs

# Simple demo generators (for presentation only)
def demo_signal(kind: str) -> np.ndarray:
    t = np.arange(N, dtype=np.float32) / Fs
    f0 = 50.0
    x = np.sin(2*np.pi*f0*t).astype(np.float32)

    if kind == "Pure_Sinusoidal (demo)":
        return x

    if kind == "Sag (demo)":
        x2 = x.copy()
        x2[30:70] *= 0.5
        return x2

    if kind == "Swell (demo)":
        x2 = x.copy()
        x2[30:70] *= 1.5
        return x2

    if kind == "Harmonics (demo)":
        x2 = x + 0.25*np.sin(2*np.pi*3*f0*t) + 0.15*np.sin(2*np.pi*5*f0*t)
        return x2.astype(np.float32)

    if kind == "Notch (demo)":
        x2 = x.copy()
        # notch-like small sharp dips near peaks
        x2[20:23] -= 0.6
        x2[70:73] -= 0.6
        return np.clip(x2, -1, 1).astype(np.float32)

    return x

DESCRIPTIONS = {
    "Pure_Sinusoidal": ("Normal sinusoidal waveform.", "No corrective action required."),
    "Sag": ("Voltage sag (dip) detected.", "Check faults, motor starting, loose connections, feeder issues."),
    "Swell": ("Voltage swell detected.", "Check capacitor switching, load rejection, regulator/AVR behavior."),
    "Interruption": ("Interruption detected (near-zero voltage).", "Inspect protective trips, upstream outages, breaker operations."),
    "Transient": ("Transient disturbance detected.", "Check switching events, lightning/surge, insulation issues."),
    "Oscillatory_Transient": ("Oscillatory transient detected.", "Check capacitor switching, resonance, power electronics switching."),
    "Harmonics": ("Harmonic distortion detected.", "Inspect non-linear loads (VFDs/rectifiers). Consider filters."),
    "Notch": ("Voltage notching detected.", "Often due to commutation in converters; check rectifier drives."),
}

# -----------------------------
# Input section
# -----------------------------
st.subheader("Input")

colA, colB = st.columns([2, 1])

with colA:
    uploaded = st.file_uploader(
        "Upload CSV containing **exactly 100 samples** (one row or one column).",
        type=["csv", "txt"]
    )

with colB:
    demo_type = st.selectbox(
        "Or generate demo signal",
        ["Pure_Sinusoidal (demo)", "Sag (demo)", "Swell (demo)", "Harmonics (demo)", "Notch (demo)"],
        index=0
    )
    gen_demo = st.button("Generate Demo")

x = None
source_label = None

if uploaded is not None:
    try:
        # Read CSV robustly
        df_raw = pd.read_csv(uploaded, header=None, dtype=str, engine="python")
        df_raw = df_raw.replace(r"^\s*$", np.nan, regex=True)
        df_raw = df_raw.replace(["nan", "NaN", "NULL", "null"], np.nan)
        df = df_raw.apply(pd.to_numeric, errors="coerce")

        # Case A: Single-signal file (one row or one column)
        # If it looks like 1x100 or 100x1, handle directly
        r, c = df.shape

        # Helper to extract a single 100-sample signal from a row
        def get_row_signal(row_idx: int):
            row = df.iloc[row_idx].to_numpy()
            row = row[~np.isnan(row)].astype(np.float32)
            return row

        # Helper to extract a single 100-sample signal from a column
        def get_col_signal(col_idx: int):
            col = df.iloc[:, col_idx].to_numpy()
            col = col[~np.isnan(col)].astype(np.float32)
            return col

        x = None
        source_label = None

        if (r == 1 and c >= N) or (c == 1 and r >= N):
            # Flatten and take first N numeric samples
            data = df.to_numpy().reshape(-1)
            data = data[~np.isnan(data)].astype(np.float32)

            if data.size < N:
                st.error(f"Found only {data.size} numeric samples. Need at least {N}.")
            else:
                x = data[:N]
                source_label = f"Uploaded single-signal: {uploaded.name}"

        else:
            # Case B: Dataset-style file (many rows)
            st.warning(
                f"Detected a dataset-style CSV with shape {df.shape}. "
                "Select a row (signal) to analyze."
            )

            max_rows = min(r, 2000)  # safety limit for UI
            row_idx = st.number_input(
                "Select signal row index",
                min_value=0,
                max_value=max_rows - 1,
                value=0,
                step=1
            )

            row_sig = get_row_signal(int(row_idx))

            if row_sig.size != N:
                st.error(
                    f"Selected row has {row_sig.size} numeric samples, expected exactly {N}. "
                    "This file may not be in 100-samples-per-row format."
                )
            else:
                x = row_sig
                source_label = f"{uploaded.name} (row {int(row_idx)})"

    except Exception as e:
        st.error(f"Could not read the file. Error: {e}")


elif gen_demo:
    x = demo_signal(demo_type)
    source_label = demo_type

# Apply user noise if a signal exists
if x is not None:
    x = add_noise(x, noise_level)

# -----------------------------
# Prediction + Analyzer Dashboard
# -----------------------------
if x is None:
    st.info("Upload a CSV or click **Generate Demo** to start.")
    st.stop()

# Predict
pred_id, conf, probs = predict_class(x)
pred_name = CLASS_NAMES[pred_id]
now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Metrics
vrms, vpeak, crest, mean, std = pq_metrics(x)
thd, V1, V3, V5 = thd_estimate_bins(x)

# Status row (instrument style)
st.markdown("---")
h1, h2, h3, h4 = st.columns([2.2, 1, 1, 1])
with h1:
    st.markdown(f"### ✅ Event Detected: **{pred_name}**")
    st.caption(f"{source_label}  •  Time: {now_str}")
with h2:
    st.metric("Confidence", f"{conf*100:.1f}%")
with h3:
    st.metric("Window", f"{N} samples")
with h4:
    st.metric("Fs", f"{Fs/1000:.1f} kHz")

# Confidence status
if conf >= 0.85:
    st.success("High confidence classification ✅")
elif conf >= 0.65:
    st.warning("Medium confidence — review waveform/spectrum ⚠️")
else:
    st.error("Low confidence — possible mixed disturbance/noise ❌")

# Instrument meters
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Vrms (p.u.)", f"{vrms:.3f}")
m2.metric("Vpeak (p.u.)", f"{vpeak:.3f}")
m3.metric("Crest Factor", f"{crest:.3f}")
m4.metric("THD (approx)", f"{thd*100:.1f}%")
m5.metric("Mean", f"{mean:.3f}")

# Description + suggested action
meaning, action = DESCRIPTIONS.get(pred_name, ("Power quality event detected.", "Review waveform and spectrum; verify with additional data."))
st.info(f"**Meaning:** {meaning}\n\n**Suggested action:** {action}")

# -----------------------------
# Plots (Waveform + Spectrum)
# -----------------------------
t_axis = np.arange(N) / Fs
freqs, mag = fft_spectrum(x, Fs)

if view_mode == "Dashboard":
    left, right = st.columns(2)

    with left:
        st.subheader("Waveform (Time Domain)")
        fig = plt.figure()
        plt.plot(t_axis, x)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        st.pyplot(fig)

    with right:
        st.subheader("Spectrum (FFT Magnitude)")
        fig2 = plt.figure()
        plt.plot(freqs, mag)
        plt.xlim(0, xlim_hz)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("|FFT|")
        plt.grid(True)
        st.pyplot(fig2)

elif view_mode == "Waveform Only":
    st.subheader("Waveform (Time Domain)")
    fig = plt.figure()
    plt.plot(t_axis, x)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    st.pyplot(fig)

else:  # Spectrum Only
    st.subheader("Spectrum (FFT Magnitude)")
    fig2 = plt.figure()
    plt.plot(freqs, mag)
    plt.xlim(0, xlim_hz)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("|FFT|")
    plt.grid(True)
    st.pyplot(fig2)

# -----------------------------
# Harmonics panel
# -----------------------------
if show_harmonics:
    st.subheader("Key Harmonics (Instrument View)")
    harm_df = pd.DataFrame(
        {
            "Harmonic": ["1st (50Hz)", "3rd (150Hz)", "5th (250Hz)"],
            "Magnitude": [V1, V3, V5],
        }
    )
    st.dataframe(harm_df, use_container_width=True)
    st.bar_chart(harm_df.set_index("Harmonic"))

# -----------------------------
# Recognition report (Top-k probabilities)
# -----------------------------
if show_topk:
    st.subheader("Recognition Report (Top-5)")
    topk = np.argsort(probs)[::-1][:5]
    report_df = pd.DataFrame(
        {
            "Rank": np.arange(1, 6),
            "Class": [CLASS_NAMES[i] for i in topk],
            "Probability": [float(probs[i]) for i in topk],
        }
    )
    st.dataframe(report_df, use_container_width=True)

# -----------------------------
# Export section (optional)
# -----------------------------
st.markdown("---")
st.subheader("Export")
export_df = pd.DataFrame(
    {
        "Metric": ["PredictedClass", "Confidence", "Vrms", "Vpeak", "CrestFactor", "THD_approx"],
        "Value": [pred_name, conf, vrms, vpeak, crest, thd],
    }
)
st.download_button(
    label="Download Summary (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="pq_analyzer_summary.csv",
    mime="text/csv",
)
