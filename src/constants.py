import numpy as np

# LSTM Architecture Constants
SEQ_LENGTH = 10  # Default L=10, can be set to 1 for comparison
NUM_SAMPLES = 10000
FS = 1000

# Cyberpunk UI Colors
CONFIGS = [
    {"id": 1, "name": "SIN 1", "default_freq": 1.0, "color": "#00f0ff"}, # Cyan/Blue
    {"id": 2, "name": "SIN 2", "default_freq": 3.0, "color": "#ff7300"}, # Orange
    {"id": 3, "name": "SIN 3", "default_freq": 5.0, "color": "#00ff00"}, # Green
    {"id": 4, "name": "SIN 4", "default_freq": 7.0, "color": "#b82aff"}, # Purple
]

CYBERPUNK_CSS = """
<style>
    /* Global App Background and Text */
    .stApp, .stMain {
        background-color: #0b0f19 !important;
        color: #ffffff !important;
    }
    
    /* Force all text-related elements to be white */
    label, .stMarkdown, p, span, div, li, ul {
        color: #ffffff !important;
    }
    
    /* Header/Title Levels */
    h1, h2, h3, h4, h5, h6 {
        color: #00f0ff !important; /* Cyberpunk Cyan for titles */
        font-family: 'Courier New', Courier, monospace;
    }
    
    /* Streamlit Specific Component Labels (Sliders, Checkboxes) */
    .stSlider label, .stCheckbox label, .stSelectbox label {
        color: #ffffff !important;
        font-weight: bold !important;
    }
    
    /* Sidebar Navigation and Content */
    section[data-testid="stSidebar"] {
        background-color: #121826 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Top Menu Bar and Header Icons */
    header[data-testid="stHeader"] {
        background-color: #0b0f19 !important;
    }
    header[data-testid="stHeader"] * {
        color: #ffffff !important;
        fill: #ffffff !important;
    }
    
    /* Streamlit Main Menu (top-right burger) */
    #MainMenu * {
        color: #ffffff !important;
        fill: #ffffff !important;
    }
    
    /* Plotly Modebar (Chart Menu) visibility */
    .modebar-container {
        background-color: rgba(18, 24, 38, 0.7) !important;
        border-radius: 4px;
    }
    .modebar-btn path {
        fill: #ffffff !important; /* Force icons to be white */
    }
    .modebar-btn:hover path {
        fill: #00f0ff !important; /* Cyan on hover */
    }
    
    /* Tab Buttons (Active and Inactive) */
    button[data-testid="stBaseButton-secondary"] p {
        color: #ffffff !important;
    }
    .st-emotion-cache-v3762v { /* This is often the tab container in recent Streamlit versions */
        color: #ffffff !important;
    }
    button[data-baseweb="tab"] div {
        color: #ffffff !important;
    }
    
    /* ==== Input Fields (Selectboxes, Text Inputs, Number Inputs) ==== */
    /* Selectbox: outer wrapper */
    .stSelectbox div[data-baseweb="select"],
    .stSelectbox div[data-baseweb="select"] > div,
    .stTextInput div[data-baseweb="input"] > div,
    .stNumberInput div[data-baseweb="input"] > div {
        background-color: #1a2235 !important;
        color: #ffffff !important;
        border: 1px solid #00f0ff !important;   /* cyan accent for visibility */
        border-radius: 4px !important;
    }

    /* Selectbox: the currently-selected value text (this is the one that was invisible) */
    .stSelectbox div[data-baseweb="select"] div[role="combobox"],
    .stSelectbox div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] [class*="valueContainer"],
    div[data-baseweb="select"] [class*="singleValue"] {
        color: #ffffff !important;
        background-color: #1a2235 !important;
        opacity: 1 !important;
    }

    /* Selectbox: the small caret / icons on the right */
    .stSelectbox div[data-baseweb="select"] svg {
        fill: #00f0ff !important;
    }

    /* Generic HTML form controls fallback */
    input, select, textarea {
        color: #ffffff !important;
        background-color: #1a2235 !important;
    }

    /* ==== Dropdown / popover menu (the open options list) ==== */
    /* Streamlit / BaseWeb portal that holds the dropdown */
    ul[role="listbox"],
    div[data-baseweb="popover"],
    div[data-baseweb="menu"],
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"] ul {
        background-color: #1a2235 !important;
        border: 1px solid #00f0ff !important;
        box-shadow: 0 4px 12px rgba(0, 240, 255, 0.25) !important;
    }

    /* Each option row */
    ul[role="listbox"] li,
    div[data-baseweb="popover"] li,
    div[data-baseweb="menu"] li,
    div[role="option"] {
        background-color: #1a2235 !important;
        color: #ffffff !important;
        font-weight: 500 !important;
    }

    /* Hover & selected state — high-contrast cyan */
    ul[role="listbox"] li:hover,
    div[data-baseweb="popover"] li:hover,
    div[data-baseweb="menu"] li:hover,
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {
        background-color: #00f0ff !important;
        color: #0b0f19 !important;            /* dark text on cyan — readable */
    }
    
    /* Metric Cards */
    div.stMetric > div {
        background-color: #1a2235 !important;
        border: 1px solid #334155 !important;
        padding: 10px;
        border-radius: 5px;
    }
    
    /* Force White on any remaining greyish elements */
    .st-at, .st-ar, .st-as, .st-ae {
        color: #ffffff !important;
    }
</style>
"""
