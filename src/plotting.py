import streamlit as st
import plotly.graph_objects as pl
import numpy as np

def create_base_plot(title):
    fig = pl.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(color="#00f0ff", size=16)),
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#121826",
        font=dict(color="#ffffff", size=13),
        margin=dict(l=40, r=40, t=60, b=50),
        xaxis=dict(
            showgrid=True,
            gridcolor="#334155",
            zerolinecolor="#475569",
            title=dict(text="t (s)", font=dict(color="#ffffff", size=13)),
            tickfont=dict(color="#ffffff"),
            linecolor="#475569",
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#334155",
            zerolinecolor="#475569",
            tickfont=dict(color="#ffffff"),
            linecolor="#475569",
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1a2235",
            bordercolor="#00f0ff",
            font=dict(color="#ffffff", size=13),
        ),
        legend=dict(
            bgcolor="rgba(26, 34, 53, 0.92)",
            bordercolor="#00f0ff",
            borderwidth=1,
            font=dict(color="#ffffff", size=13),
            x=1.0,
            xanchor="right",
            y=1.0,
            yanchor="top",
        ),
    )
    return fig

def plot_signals(t, signals, active_ids, params, mixed_pure, mixed_noisy, active_filters, predictions_m10, predictions_m1):
    # 1. INDIVIDUAL SINUSOIDS
    fig_ind = create_base_plot("INDIVIDUAL SINUSOIDS")
    for id in active_ids:
        p = params[id]
        fig_ind.add_trace(pl.Scatter(x=t, y=signals[id], mode='lines', name=f"{p['name']} pure", line=dict(color=p["color"], width=2)))
    st.plotly_chart(fig_ind, width='stretch')

    # 2. COMBINED SIGNAL - CLEAN
    fig_clean = create_base_plot("COMBINED SIGNAL - CLEAN (NO NOISE)")
    fig_clean.add_trace(pl.Scatter(x=t, y=mixed_pure, mode='lines', name="mixed pure", line=dict(color="#ffffff", width=2)))
    st.plotly_chart(fig_clean, width='stretch')

    # 3. COMBINED SIGNAL - WITH NOISE
    fig_noisy = create_base_plot("COMBINED SIGNAL - WITH NOISE")
    fig_noisy.add_trace(pl.Scatter(x=t, y=mixed_noisy, mode='lines', name="mixed noisy", line=dict(color="#cbd5e1", width=1.5, dash='dash')))
    st.plotly_chart(fig_noisy, width='stretch')

    # 4. EXTRACTED FREQUENCIES (RESEARCH COMPARISON)
    fig_ext = create_base_plot("EXTRACTED FREQUENCIES - LSTM PERFORMANCE COMPARISON")
    for id in active_filters:
        p = params[id]
        # Target Ground Truth
        fig_ext.add_trace(pl.Scatter(x=t, y=signals[id], mode='lines', name=f"Target {p['name']}", line=dict(color=p["color"], width=1, dash='dash')))
        
        # LSTM Prediction for L=10
        if predictions_m10 and id in predictions_m10:
            fig_ext.add_trace(pl.Scatter(x=t, y=predictions_m10[id], mode='lines', name=f"LSTM L=10 Output", line=dict(color="#00f0ff", width=2)))
            
        # LSTM Prediction for L=1
        if predictions_m1 and id in predictions_m1:
            fig_ext.add_trace(pl.Scatter(x=t, y=predictions_m1[id], mode='lines', name=f"LSTM L=1 Output", line=dict(color="#ff0055", width=2)))

    st.plotly_chart(fig_ext, width='stretch')

def plot_loss(history_m10, history_m1):
    fig = create_base_plot("LSTM TRAINING LOSS COMPARISON")
    if history_m10:
        fig.add_trace(pl.Scatter(y=history_m10['train_loss'], mode='lines', name="L=10 Train Loss", line=dict(color="#00f0ff")))
        fig.add_trace(pl.Scatter(y=history_m10['test_loss'], mode='lines', name="L=10 Test Loss", line=dict(color="#00f0ff", dash='dash')))

    if history_m1:
        fig.add_trace(pl.Scatter(y=history_m1['train_loss'], mode='lines', name="L=1 Train Loss", line=dict(color="#ff0055")))
        fig.add_trace(pl.Scatter(y=history_m1['test_loss'], mode='lines', name="L=1 Test Loss", line=dict(color="#ff0055", dash='dash')))
    st.plotly_chart(fig, width='stretch')


def plot_snr_history(history_m10, history_m1):
    fig = create_base_plot("SNR IMPROVEMENT OVER EPOCHS (dB)")
    fig.update_xaxes(title_text="epoch")
    fig.update_yaxes(title_text="SNR gain (dB)")
    if history_m10 and history_m10.get("test_snr_gain"):
        fig.add_trace(pl.Scatter(y=history_m10["test_snr_gain"], mode='lines', name="L=10 SNR gain (test)", line=dict(color="#00f0ff")))
    if history_m1 and history_m1.get("test_snr_gain"):
        fig.add_trace(pl.Scatter(y=history_m1["test_snr_gain"], mode='lines', name="L=1 SNR gain (test)", line=dict(color="#ff0055")))
    st.plotly_chart(fig, width='stretch')


def _fft_mag(signal, fs):
    n = len(signal)
    if n == 0:
        return np.array([]), np.array([])
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(fft_vals) * 2.0 / n
    return freqs, mag


def plot_fft_comparison(clean, noisy, pred_m10, pred_m1, fs=1000, f_max=25.0, title_suffix=""):
    """Spectral view of the bandpass behavior: input/output magnitude spectra."""
    fig = create_base_plot(f"FFT MAGNITUDE SPECTRUM {title_suffix}".strip())
    fig.update_xaxes(title_text="frequency (Hz)", range=[0, f_max])
    fig.update_yaxes(title_text="|X(f)|")

    f_c, m_c = _fft_mag(clean, fs)
    fig.add_trace(pl.Scatter(x=f_c, y=m_c, mode='lines', name="Target (clean)", line=dict(color="#ffffff", dash='dash', width=1)))

    f_n, m_n = _fft_mag(noisy, fs)
    fig.add_trace(pl.Scatter(x=f_n, y=m_n, mode='lines', name="Noisy input", line=dict(color="#cbd5e1", width=1.5), opacity=0.6))

    if pred_m10 is not None and len(pred_m10) > 0:
        f10, m10 = _fft_mag(pred_m10, fs)
        fig.add_trace(pl.Scatter(x=f10, y=m10, mode='lines', name="LSTM L=10 output", line=dict(color="#00f0ff", width=2)))

    if pred_m1 is not None and len(pred_m1) > 0:
        f1, m1 = _fft_mag(pred_m1, fs)
        fig.add_trace(pl.Scatter(x=f1, y=m1, mode='lines', name="LSTM L=1 output", line=dict(color="#ff0055", width=2)))

    st.plotly_chart(fig, width='stretch')


def plot_custom_lab(t, clean, noisy, pred_m10, pred_m1):
    fig = create_base_plot("CUSTOM LAB: LSTM RECONSTRUCTION COMPARISON")
    
    # Ground Truth
    fig.add_trace(pl.Scatter(x=t, y=clean, mode='lines', name="Ground Truth (Clean)", line=dict(color="#ffffff", dash='dash', width=1)))
    
    # Noisy Input
    fig.add_trace(pl.Scatter(x=t, y=noisy, mode='lines', name="Noisy Input", opacity=0.55, line=dict(color="#cbd5e1", width=1.5)))
    
    # L=10 Output
    if pred_m10 is not None:
        fig.add_trace(pl.Scatter(x=t, y=pred_m10, mode='lines', name="L=10 Model Prediction", line=dict(color="#00f0ff", width=2)))
        
    # L=1 Output
    if pred_m1 is not None:
        fig.add_trace(pl.Scatter(x=t, y=pred_m1, mode='lines', name="L=1 Model Prediction", line=dict(color="#ff0055", width=2)))
        
    st.plotly_chart(fig, width='stretch')
