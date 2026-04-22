import streamlit as st
import numpy as np
import os
from src.constants import CONFIGS, CYBERPUNK_CSS
from src.signal_generator import SignalGenerator
from src.ui_components import render_signal_card, render_toggles, render_custom_lab_controls
from src.plotting import plot_signals, plot_loss, plot_custom_lab, plot_fft_comparison, plot_snr_history
from src.train import calculate_snr
from src.inference import load_model, predict_signal

@st.cache_resource
def get_models():
    m10, hist10, l10 = None, None, 10
    m1, hist1, l1 = None, None, 1
    if os.path.exists("lstm_filter_L10.pth"):
        m10, hist10, l10 = load_model("lstm_filter_L10.pth")
    if os.path.exists("lstm_filter_L1.pth"):
        m1, hist1, l1 = load_model("lstm_filter_L1.pth")
    return (m10, hist10, l10), (m1, hist1, l1)

def run_app():
    st.set_page_config(layout="wide", page_title="Signal Filter - AI Research", page_icon="📡")
    st.markdown(CYBERPUNK_CSS, unsafe_allow_html=True)
    st.title("📡 Dynamic Band-Pass Filter (LSTM Research)")
    m10_d, m1_d = get_models()
    
    with st.sidebar:
        st.header("Research Control")
        show_research = st.toggle("Show Research Dashboard", value=False)
        st.info("RTX 5080 GPU Acceleration: Active")

    tab1, tab2 = st.tabs(["🎛️ Standard Signal Hub", "🧪 Custom Inference Lab"])

    with tab1:
        c_g1, c_g2 = st.columns(2)
        with c_g1: fs = st.slider("SAMPLE RATE FS (HZ)", 100, 2000, 1000, 100)
        with c_g2: n_cyc = st.slider("N CYCLES (OF LOWEST FREQ)", 1, 20, 5, 1)
        st.markdown("#### Signal Parameters")
        cols = st.columns(4)
        params = {c['id']: render_signal_card(cols[i], c) for i, c in enumerate(CONFIGS)}
        a_sigs, a_filters = render_toggles(params)
        gen = SignalGenerator(fs=fs, n_cycles=n_cyc, lowest_freq=min([p["freq"] for p in params.values()]))
        sigs_p = {id: gen.generate_sine(p["freq"], p["amplitude"], p["phase"]) for id, p in params.items()}
        sigs_n = {id: gen.add_noise(sigs_p[id], p["noise"] * p["amplitude"]) for id, p in params.items()}
        m_p = gen.combine_signals([sigs_p[id] for id in a_sigs])
        m_n = gen.combine_signals([sigs_n[id] for id in a_sigs])
        p10, p1 = {}, {}
        if a_filters:
            for fid in a_filters:
                if m10_d[0]: p10[fid] = predict_signal(m10_d[0], m_n, fid, m10_d[2])
                if m1_d[0]: p1[fid] = predict_signal(m1_d[0], m_n, fid, m1_d[2])
        st.markdown("---")
        plot_signals(gen.t, sigs_p, a_sigs, params, m_p, m_n, a_filters, p10, p1)
        if show_research:
            st.markdown("### 🔬 Research Dashboard")
            plot_loss(m10_d[1], m1_d[1])
            plot_snr_history(m10_d[1], m1_d[1])
            if a_filters:
                fid0 = a_filters[0]
                plot_fft_comparison(
                    sigs_p[fid0], m_n,
                    p10.get(fid0), p1.get(fid0),
                    fs=fs, f_max=max(25.0, 2.0 * max(pp["freq"] for pp in params.values())),
                    title_suffix=f"(Target {params[fid0]['name']})",
                )
            cr1, cr2 = st.columns(2)
            with cr1:
                for fid in a_filters:
                    p = params[fid]
                    clean_t = sigs_p[fid]
                    snr_in = calculate_snr(clean_t, m_n - clean_t)
                    if fid in p10:
                        mse10 = np.mean((clean_t - p10[fid]) ** 2)
                        snr_out10 = calculate_snr(clean_t, p10[fid] - clean_t)
                        st.write(f"- L=10 {p['name']} MSE `{mse10:.6f}` | SNR gain `{snr_out10 - snr_in:+.2f} dB`")
                    if fid in p1:
                        mse1 = np.mean((clean_t - p1[fid]) ** 2)
                        snr_out1 = calculate_snr(clean_t, p1[fid] - clean_t)
                        st.write(f"- L=1  {p['name']} MSE `{mse1:.6f}` | SNR gain `{snr_out1 - snr_in:+.2f} dB`")
            with cr2:
                st.metric("L=10 Val Loss", f"{min(m10_d[1]['test_loss']):.5f}" if m10_d[1] else "N/A")
                st.metric("L=1 Val Loss", f"{min(m1_d[1]['test_loss']):.5f}" if m1_d[1] else "N/A")

    with tab2:
        lab = render_custom_lab_controls()
        gen_lab = SignalGenerator(fs=1000, n_cycles=5, lowest_freq=lab["freq"])
        c_lab = gen_lab.generate_sine(lab["freq"], lab["amplitude"], lab["phase"])
        n_lab = gen_lab.generate_sine(lab["freq"], lab["amplitude"], lab["phase"]) + np.random.normal(0, lab["noise"]*lab["amplitude"], len(c_lab))
        p10_l, p1_l = None, None
        if m10_d[0]: p10_l = predict_signal(m10_d[0], n_lab, lab["target_id"], m10_d[2])
        if m1_d[0]: p1_l = predict_signal(m1_d[0], n_lab, lab["target_id"], m1_d[2])
        st.markdown("---")
        plot_custom_lab(gen_lab.t, c_lab, n_lab, p10_l, p1_l)
        cl1, cl2 = st.columns(2)
        with cl1:
            if p10_l is not None: st.metric("L=10 Lab MSE", f"{np.mean((c_lab - p10_l)**2):.6f}")
        with cl2:
            if p1_l is not None: st.metric("L=1 Lab MSE", f"{np.mean((c_lab - p1_l)**2):.6f}")

if __name__ == "__main__":
    run_app()
