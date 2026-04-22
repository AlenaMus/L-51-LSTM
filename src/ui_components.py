import streamlit as st
import numpy as np
from src.constants import CONFIGS

def render_signal_card(col, config):
    with col:
        st.markdown(f"<h4 style='color: {config['color']};'>● {config['name']}</h4>", unsafe_allow_html=True)
        freq = st.slider(f"Freq (Hz) {config['id']}", 0.1, 20.0, config['default_freq'], 0.1, key=f"f_{config['id']}")
        phase = st.slider(f"Phase (rad) {config['id']}", 0.0, 2*np.pi, 0.0, 0.1, key=f"p_{config['id']}")
        amp = st.slider(f"Amplitude {config['id']}", 0.0, 5.0, 1.0, 0.1, key=f"a_{config['id']}")
        noise = st.slider(f"Noise σ {config['id']}", 0.0, 0.5, 0.0, 0.01, key=f"n_{config['id']}")
        return {
            "freq": freq, "phase": phase, "amplitude": amp, "noise": noise,
            "color": config['color'], "name": config['name']
        }

def render_toggles(params):
    col_t1, col_t2 = st.columns(2)
    active_signals = []
    active_filters = []
    
    with col_t1:
        st.markdown("##### COMBINE INTO MIXED SIGNAL")
        cols = st.columns(4)
        for i, c in enumerate(CONFIGS):
            with cols[i]:
                if st.checkbox(f"{c['name']} ({params[c['id']]['freq']} Hz)", value=True, key=f"mix_{c['id']}"):
                    active_signals.append(c['id'])
                    
    with col_t2:
        st.markdown("##### APPLY BANDPASS FILTER (ON NOISY MIX)")
        cols = st.columns(4)
        for i, c in enumerate(CONFIGS):
            with cols[i]:
                if st.checkbox(f"{c['name']} ({params[c['id']]['freq']} Hz)", value=True, key=f"filter_{c['id']}"):
                    active_filters.append(c['id'])
    return active_signals, active_filters
def render_custom_lab_controls():
    st.markdown("#### 🧪 Custom Signal Configuration")
    c1, c2, c3, c4 = st.columns(4)
    with c1: freq = st.slider("Custom Freq (Hz)", 0.1, 20.0, 4.0, 0.1, key="cust_f")
    with c2: phase = st.slider("Custom Phase (rad)", 0.0, 2*np.pi, 0.0, 0.1, key="cust_p")
    with c3: amp = st.slider("Custom Amplitude", 0.0, 5.0, 1.0, 0.1, key="cust_a")
    with c4: noise = st.slider("Custom Noise σ", 0.0, 1.0, 0.2, 0.01, key="cust_n")
    
    st.markdown("#### 🎯 Filter Target Selection (C Vector)")
    target_name = st.selectbox("Select which frequency the LSTM should 'Target' (C-vector)", 
                              options=[c['name'] for c in CONFIGS], index=1)
    target_id = next(c['id'] for c in CONFIGS if c['name'] == target_name)
    
    return {"freq": freq, "phase": phase, "amplitude": amp, "noise": noise, "target_id": target_id}
