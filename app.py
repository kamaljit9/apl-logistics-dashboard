import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ─────────────────────────────────────────────────
st.set_page_config(
    page_title="APL Logistics – Late Delivery Risk Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0f1117; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2a 0%, #1a2744 100%);
        border-right: 1px solid #1e3a5f;
    }
    section[data-testid="stSidebar"] * { color: #cdd9e8 !important; }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stMultiSelect label {
        color: #88aacc !important; font-size: 0.8rem !important;
        font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.05em;
    }
    .metric-card { background: linear-gradient(135deg, #141d2e 0%, #1a2744 100%);
        border: 1px solid #1e3a5f; border-radius: 12px; padding: 20px 24px; text-align: center; }
    .metric-card .label { font-size: 0.75rem; font-weight: 600; color: #7899bb;
        text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px; }
    .metric-card .value { font-size: 2.2rem; font-weight: 700; line-height: 1; }
    .metric-card .delta { font-size: 0.78rem; color: #7899bb; margin-top: 6px; }
    .metric-red .value { color: #ff4b6e; }
    .metric-orange .value { color: #ff9a3c; }
    .metric-green .value { color: #00c896; }
    .metric-blue .value { color: #4da6ff; }
    .section-header { background: linear-gradient(90deg, #1a2744 0%, transparent 100%);
        border-left: 4px solid #2563eb; padding: 10px 16px;
        border-radius: 0 8px 8px 0; margin: 24px 0 16px 0; }
    .section-header h3 { color: #e2eaf4 !important; font-size: 1.05rem; font-weight: 600; margin: 0; }
    .section-header p { color: #7899bb; font-size: 0.8rem; margin: 2px 0 0 0; }
    .pred-box-high { background: linear-gradient(135deg, #2d0a0a, #3d1010);
        border: 1px solid #ff4b6e; border-radius: 12px; padding: 20px; text-align: center; }
    .pred-box-med  { background: linear-gradient(135deg, #2d1a00, #3d2800);
        border: 1px solid #ff9800; border-radius: 12px; padding: 20px; text-align: center; }
    .pred-box-low  { background: linear-gradient(135deg, #002d1a, #003d25);
        border: 1px solid #00c896; border-radius: 12px; padding: 20px; text-align: center; }
    .pred-box-high h2, .pred-box-med h2, .pred-box-low h2 { margin: 0; font-size: 1.8rem; }
    .pred-box-high p, .pred-box-med p, .pred-box-low p { margin: 4px 0 0 0; color: #aac0d0; font-size: 0.85rem; }
    .logo-area { text-align: center; padding: 20px 0 24px 0;
        border-bottom: 1px solid #1e3a5f; margin-bottom: 20px; }
    .logo-area .company { font-size: 1.1rem; font-weight: 700; color: #4da6ff !important; letter-spacing: 0.03em; }
    .logo-area .subtitle { font-size: 0.72rem; color: #5577aa !important; margin-top: 2px; }
    div[data-testid="stMetric"] { background: #141d2e; border: 1px solid #1e3a5f;
        border-radius: 10px; padding: 12px 16px; }
    div[data-testid="stMetric"] label { color: #7899bb !important; font-size: 0.75rem !important;
        text-transform: uppercase; letter-spacing: 0.05em; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e2eaf4 !important; font-size: 1.6rem !important; font-weight: 700 !important; }
    .stTabs [data-baseweb="tab-list"] { background: #141d2e; border-radius: 10px; padding: 4px; gap: 4px; }
    .stTabs [data-baseweb="tab"] { background: transparent; color: #7899bb; border-radius: 8px;
        font-weight: 500; font-size: 0.85rem; }
    .stTabs [aria-selected="true"] { background: #2563eb !important; color: white !important; }
    h1 { color: #e2eaf4 !important; }
    h2 { color: #c5d8ee !important; }
    h3 { color: #aac0d0 !important; }
</style>
""", unsafe_allow_html=True)

# ── RELATIVE PATH HELPER ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_path(filename):
    return os.path.join(BASE_DIR, filename)

# ── LOAD ARTIFACTS ───────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open(get_path('xgb_model.pkl'), 'rb') as f:
        xgb_model = pickle.load(f)
    with open(get_path('rf_model.pkl'), 'rb') as f:
        rf_model = pickle.load(f)
    with open(get_path('lr_model.pkl'), 'rb') as f:
        lr_model = pickle.load(f)
    with open(get_path('scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(get_path('meta.json'), 'r') as f:
        meta = json.load(f)
    return xgb_model, rf_model, lr_model, scaler, meta

@st.cache_data
def load_predictions():
    return pd.read_csv(get_path('test_predictions.csv'))

xgb_model, rf_model, lr_model, scaler, meta = load_artifacts()
pred_df = load_predictions()

def risk_cat(p, threshold=0.70):
    if p >= threshold: return "High Risk"
    elif p >= 0.40: return "Medium Risk"
    return "Low Risk"

pred_df['risk_category'] = pred_df['xgb_prob'].apply(risk_cat)

PLOTLY_TEMPLATE = dict(
    paper_bgcolor='#0f1117', plot_bgcolor='#141d2e',
    font=dict(family='Inter', color='#c5d8ee', size=12),
    xaxis=dict(gridcolor='#1e3a5f', linecolor='#1e3a5f', tickcolor='#7899bb'),
    yaxis=dict(gridcolor='#1e3a5f', linecolor='#1e3a5f', tickcolor='#7899bb'),
    colorway=['#4da6ff','#ff4b6e','#00c896','#ff9a3c','#a78bfa','#f472b6'],
    margin=dict(l=30, r=20, t=40, b=30)
)

# ── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class='logo-area'>
        <div style='font-size:2rem'>🚚</div>
        <div class='company'>APL LOGISTICS</div>
        <div class='subtitle'>KWE Group · Risk Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎛️ Filters & Controls")

    shipping_modes = ['All'] + sorted(pred_df['Shipping Mode'].dropna().unique().tolist())
    sel_mode = st.selectbox("Shipping Mode", shipping_modes)

    markets = ['All'] + sorted(pred_df['Market'].dropna().unique().tolist())
    sel_market = st.selectbox("Market / Region", markets)

    segments = ['All'] + sorted(pred_df['Customer Segment'].dropna().unique().tolist())
    sel_segment = st.selectbox("Customer Segment", segments)

    risk_threshold = st.slider("High-Risk Threshold (%)", 40, 90, 70, 5,
                                help="Orders above this probability are flagged as High Risk")

    st.markdown("---")
    st.markdown("### 📊 Model Selection")
    active_model = st.radio("Active Prediction Model",
                             ["XGBoost ⭐", "Random Forest", "Logistic Regression"])

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#4a6888; text-align:center; padding: 8px 0;'>
        Unified Mentor · Data Science Program<br>
        APL Logistics (KWE Group)<br>
        Late Delivery Risk Prediction v1.0
    </div>""", unsafe_allow_html=True)

# ── APPLY FILTERS ────────────────────────────────────────────────
fdf = pred_df.copy()
if sel_mode != 'All':    fdf = fdf[fdf['Shipping Mode'] == sel_mode]
if sel_market != 'All':  fdf = fdf[fdf['Market'] == sel_market]
if sel_segment != 'All': fdf = fdf[fdf['Customer Segment'] == sel_segment]

if 'XGBoost' in active_model:
    prob_col = 'xgb_prob'
elif 'Random Forest' in active_model:
    prob_col = 'rf_prob' if 'rf_prob' in fdf.columns else 'xgb_prob'
else:  # Logistic Regression
    prob_col = 'lr_prob' if 'lr_prob' in fdf.columns else 'xgb_prob'

fdf['risk_category'] = fdf[prob_col].apply(lambda p: risk_cat(p, risk_threshold/100))

high_risk_count = (fdf['risk_category'] == 'High Risk').sum()
med_risk_count  = (fdf['risk_category'] == 'Medium Risk').sum()
low_risk_count  = (fdf['risk_category'] == 'Low Risk').sum()
total = len(fdf)
avg_prob = fdf[prob_col].mean() * 100

# ── HEADER ───────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3,1])
with col_h1:
    st.markdown("""
    <h1 style='margin:0; font-size:1.7rem; font-weight:700;'>
        🚚 Late Delivery Risk Intelligence Dashboard
    </h1>
    <p style='color:#7899bb; margin:4px 0 20px 0; font-size:0.85rem;'>
        APL Logistics (KWE Group) · Global Supply Chain Operations · Unified Mentor
    </p>""", unsafe_allow_html=True)
with col_h2:
    st.markdown(f"""
    <div style='text-align:right; padding-top:8px;'>
        <span style='background:#1a2744; border:1px solid #2563eb; border-radius:20px;
                     padding:4px 14px; font-size:0.78rem; color:#4da6ff; font-weight:600;'>
            {total:,} Orders Analyzed
        </span>
    </div>""", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  Risk Overview",
    "🔍  Order Prediction",
    "🗺️  Region & Mode Analysis",
    "⚠️  Operations Panel",
    "🤖  Model Performance"
])

# ═══════════════════════════════════════════════════════════════
# TAB 1 — RISK OVERVIEW
# ═══════════════════════════════════════════════════════════════
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "metric-red",    "🔴 High Risk Orders",     f"{high_risk_count:,}", f"{high_risk_count/total*100:.1f}% of total"),
        (c2, "metric-orange", "🟠 Medium Risk Orders",   f"{med_risk_count:,}",  f"{med_risk_count/total*100:.1f}% of total"),
        (c3, "metric-green",  "🟢 Low Risk Orders",      f"{low_risk_count:,}",  f"{low_risk_count/total*100:.1f}% of total"),
        (c4, "metric-blue",   "📈 Avg Risk Probability", f"{avg_prob:.1f}%", "Across all filtered orders"),
    ]
    for col, cls, label, val, delta in cards:
        with col:
            st.markdown(f"""
            <div class='metric-card {cls}'>
                <div class='label'>{label}</div>
                <div class='value'>{val}</div>
                <div class='delta'>{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-header'><h3>Risk Category Distribution</h3></div>", unsafe_allow_html=True)
        risk_counts = fdf['risk_category'].value_counts()
        colors = {'High Risk':'#ff4b6e','Medium Risk':'#ff9a3c','Low Risk':'#00c896'}
        fig = go.Figure(go.Pie(
            labels=risk_counts.index.tolist(), values=risk_counts.values.tolist(),
            marker_colors=[colors.get(l,'#4da6ff') for l in risk_counts.index],
            hole=0.55, textinfo='label+percent', textfont_size=12,
            hovertemplate="<b>%{label}</b><br>Orders: %{value:,}<br>Share: %{percent}<extra></extra>"
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=300,
            annotations=[dict(text=f"<b>{total:,}</b><br>Orders", x=0.5, y=0.5,
                              font=dict(size=14, color='#e2eaf4'), showarrow=False)])
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-header'><h3>Risk Probability Distribution</h3></div>", unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=fdf[prob_col], nbinsx=50, marker_color='#4da6ff', opacity=0.7))
        fig2.add_vline(x=risk_threshold/100, line_dash="dash", line_color="#ff4b6e", line_width=2,
                       annotation_text=f"High Risk Threshold ({risk_threshold}%)",
                       annotation_font_color="#ff4b6e", annotation_font_size=11)
        fig2.update_layout(**PLOTLY_TEMPLATE, height=300,
                            xaxis_title="Late Delivery Probability", yaxis_title="Number of Orders")
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("<div class='section-header'><h3>Late Delivery Risk by Shipping Mode</h3></div>", unsafe_allow_html=True)
        sm = pd.Series(meta['shipping_mode_risk']).sort_values(ascending=False).reset_index()
        sm.columns = ['Mode','Risk Rate']
        sm['Risk %'] = (sm['Risk Rate']*100).round(1)
        fig3 = go.Figure(go.Bar(
            x=sm['Mode'], y=sm['Risk %'],
            marker_color=['#ff4b6e' if r>=0.7 else '#ff9a3c' if r>=0.4 else '#00c896' for r in sm['Risk Rate']],
            text=sm['Risk %'].apply(lambda x: f"{x}%"), textposition='outside',
            hovertemplate="<b>%{x}</b><br>Late Risk: %{y:.1f}%<extra></extra>"
        ))
        fig3.update_layout(**PLOTLY_TEMPLATE, height=280, yaxis_title="Late Delivery Rate (%)")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.markdown("<div class='section-header'><h3>Top 10 Regions by Risk</h3></div>", unsafe_allow_html=True)
        rr = pd.Series(meta['region_risk_full']).sort_values(ascending=False).head(10).reset_index()
        rr.columns = ['Region','Risk Rate']
        rr['Risk %'] = (rr['Risk Rate']*100).round(1)
        fig4 = go.Figure(go.Bar(
            y=rr['Region'], x=rr['Risk %'], orientation='h',
            marker_color=['#ff4b6e' if r>=0.7 else '#ff9a3c' for r in rr['Risk Rate']],
            text=rr['Risk %'].apply(lambda x: f"{x}%"), textposition='outside',
            hovertemplate="<b>%{y}</b><br>Late Risk: %{x:.1f}%<extra></extra>"
        ))
        fig4.update_layout(**PLOTLY_TEMPLATE, height=280, xaxis_title="Late Delivery Rate (%)")
        st.plotly_chart(fig4, use_container_width=True)

    if 'Random Forest' in active_model:
        fi_key, fi_label, fi_color = 'rf_fi', 'Random Forest', '#ff9a3c'
        show_fi_note = False
    elif 'Logistic' in active_model:
        fi_key, fi_label, fi_color = 'xgb_fi', 'XGBoost', '#4da6ff'
        show_fi_note = True
    else:
        fi_key, fi_label, fi_color = 'xgb_fi', 'XGBoost', '#4da6ff'
        show_fi_note = False
    st.markdown(f"<div class='section-header'><h3>Top Risk Drivers — Feature Importance ({fi_label})</h3></div>", unsafe_allow_html=True)
    if show_fi_note:
        st.info("ℹ️ Logistic Regression does not produce feature importance scores. Showing XGBoost importance for reference.")
    fi = pd.Series(meta[fi_key]).sort_values(ascending=True).tail(12)
    fig5 = go.Figure(go.Bar(
        y=fi.index.tolist(), x=(fi.values*100).tolist(), orientation='h',
        marker_color=fi_color,
        text=[f"{v*100:.1f}%" for v in fi.values], textposition='outside',
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>"
    ))
    fig5.update_layout(**PLOTLY_TEMPLATE, height=360, xaxis_title="Feature Importance (%)")
    st.plotly_chart(fig5, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 2 — ORDER-LEVEL PREDICTION
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'><h3>🔍 Individual Order Risk Prediction</h3><p>Change any input below — prediction updates automatically in real time</p></div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📦 Order Details**")
        inp_shipping_mode  = st.selectbox("Shipping Mode", ['Standard Class','Second Class','First Class','Same Day'], key="sm")
        inp_order_status   = st.selectbox("Order Status", ['COMPLETE','PENDING','PENDING_PAYMENT','PROCESSING','ON_HOLD','CLOSED','CANCELED'], key="os")
        inp_scheduled_days = st.number_input("Scheduled Shipping Days", 1, 7, 4, key="sd")
        inp_real_days      = st.number_input("Actual Shipping Days", 0, 7, 4, key="rd")
        inp_quantity       = st.number_input("Order Item Quantity", 1, 5, 2, key="qty")

    with col2:
        st.markdown("**🌍 Customer & Market**")
        inp_market   = st.selectbox("Market", ['LATAM','Europe','Pacific Asia','USCA','Africa'], key="mkt")
        inp_segment  = st.selectbox("Customer Segment", ['Consumer','Corporate','Home Office'], key="seg")
        inp_region   = st.selectbox("Order Region", sorted(meta['region_risk_full'].keys()), key="reg")
        inp_payment  = st.selectbox("Payment Type", ['DEBIT','TRANSFER','PAYMENT','CASH'], key="pay")

    with col3:
        st.markdown("**💰 Financial Details**")
        inp_product_price = st.number_input("Product Price ($)", 5.0, 2000.0, 99.99, key="pp")
        inp_discount_rate = st.number_input("Discount Rate", 0.0, 0.9, 0.1, 0.05, key="dr")
        inp_benefit       = st.number_input("Benefit per Order ($)", -500.0, 1000.0, 50.0, key="ben")
        inp_sales         = st.number_input("Sales per Customer ($)", 7.0, 2000.0, 200.0, key="sal")
        inp_profit_ratio  = st.number_input("Profit Ratio", -1.0, 0.5, 0.2, 0.05, key="pr")
        inp_category      = st.selectbox("Category Name", sorted(meta['le_dict']['Category Name']), key="cat")

    delay_gap = inp_real_days - inp_scheduled_days
    gap_color = "#ff4b6e" if delay_gap > 0 else "#00c896" if delay_gap < 0 else "#ff9a3c"
    gap_label = f"+{delay_gap} days LATE" if delay_gap > 0 else f"{delay_gap} days EARLY" if delay_gap < 0 else "ON TIME"
    st.markdown(f"""
    <div style='background:#141d2e;border:1px solid #1e3a5f;border-radius:10px;padding:12px 20px;margin:12px 0;
                 display:flex;gap:30px;flex-wrap:wrap;align-items:center;'>
        <span style='font-size:0.8rem;color:#7899bb;'>📋 Current Inputs:</span>
        <span style='font-size:0.85rem;color:#c5d8ee;'>Mode: <b>{inp_shipping_mode}</b></span>
        <span style='font-size:0.85rem;color:#c5d8ee;'>Scheduled: <b>{inp_scheduled_days}d</b></span>
        <span style='font-size:0.85rem;color:#c5d8ee;'>Actual: <b>{inp_real_days}d</b></span>
        <span style='font-size:0.85rem;font-weight:700;color:{gap_color};'>Delay Gap: {gap_label}</span>
        <span style='font-size:0.85rem;color:#c5d8ee;'>Region: <b>{inp_region}</b></span>
        <span style='font-size:0.85rem;color:#c5d8ee;'>Status: <b>{inp_order_status}</b></span>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    if True:
        mode_risk_map = {'Standard Class':3,'Second Class':2,'First Class':1,'Same Day':0}
        region_rate   = meta['region_late_rate'].get(inp_region, 0.55)

        shipping_delay_gap = inp_real_days - inp_scheduled_days
        shipping_pressure  = inp_scheduled_days / (inp_quantity + 1)
        order_complexity   = inp_quantity * inp_product_price * (1 + inp_discount_rate)
        profit_pressure    = inp_benefit / (inp_sales + 1)
        mode_flag          = mode_risk_map.get(inp_shipping_mode, 2)

        def safe_encode(col, val):
            classes = meta['le_dict'][col]
            return classes.index(val) if val in classes else 0

        feat = np.array([[
            inp_real_days, inp_scheduled_days, inp_benefit, inp_sales,
            0, 0,
            inp_discount_rate * inp_product_price, inp_discount_rate,
            inp_product_price, inp_profit_ratio, inp_quantity,
            inp_sales, inp_product_price * inp_quantity * (1 - inp_discount_rate),
            inp_benefit, inp_product_price,
            shipping_pressure, shipping_delay_gap, order_complexity,
            mode_flag, profit_pressure, region_rate,
            safe_encode('Type', inp_payment),
            safe_encode('Category Name', inp_category),
            safe_encode('Customer Segment', inp_segment),
            0,
            safe_encode('Market', inp_market),
            safe_encode('Order Region', inp_region),
            safe_encode('Order Status', inp_order_status),
            safe_encode('Shipping Mode', inp_shipping_mode)
        ]])

        xgb_prob = xgb_model.predict_proba(feat)[0][1]
        rf_prob  = rf_model.predict_proba(feat)[0][1]
        lr_prob  = lr_model.predict_proba(scaler.transform(feat))[0][1]

        if 'Random Forest' in active_model:
            active_prob, active_model_name = rf_prob, 'Random Forest'
        elif 'Logistic' in active_model:
            active_prob, active_model_name = lr_prob, 'Logistic Regression'
        else:
            active_prob, active_model_name = xgb_prob, 'XGBoost'

        risk_label = "High Risk" if active_prob >= risk_threshold/100 else ("Medium Risk" if active_prob >= 0.40 else "Low Risk")
        box_class  = "pred-box-high" if risk_label == "High Risk" else ("pred-box-med" if risk_label == "Medium Risk" else "pred-box-low")
        emoji      = "🔴" if risk_label == "High Risk" else ("🟠" if risk_label == "Medium Risk" else "🟢")
        rec        = ("Immediate action — consider rerouting or expediting" if risk_label == "High Risk"
                      else "Flag for review — schedule proactive communication" if risk_label == "Medium Risk"
                      else "Standard monitoring — no immediate intervention needed")

        r1, r2, r3 = st.columns([1.2, 1, 1])
        with r1:
            st.markdown(f"""
            <div class='{box_class}'>
                <h2>{emoji} {risk_label}</h2>
                <div style='font-size:3rem;font-weight:900;color:#fff;margin:8px 0;'>{active_prob*100:.1f}%</div>
                <p>Late Delivery Probability ({active_model_name})</p>
                <p style='margin-top:10px;font-size:0.8rem;color:#aac0d0;'>📋 {rec}</p>
            </div>""", unsafe_allow_html=True)

        with r2:
            st.markdown("**Model Consensus**")
            for name, prob in [("XGBoost ⭐", xgb_prob), ("Random Forest", rf_prob), ("Logistic Reg.", lr_prob)]:
                pct = prob * 100
                bar_color = "#ff4b6e" if pct >= 70 else "#ff9a3c" if pct >= 40 else "#00c896"
                st.markdown(f"""
                <div style='margin-bottom:10px;'>
                    <div style='display:flex;justify-content:space-between;margin-bottom:3px;'>
                        <span style='font-size:0.8rem;color:#aac0d0;'>{name}</span>
                        <span style='font-size:0.8rem;font-weight:700;color:{bar_color};'>{pct:.1f}%</span>
                    </div>
                    <div style='background:#0f1117;border-radius:4px;height:8px;'>
                        <div style='background:{bar_color};width:{min(pct,100)}%;height:8px;border-radius:4px;'></div>
                    </div>
                </div>""", unsafe_allow_html=True)

        with r3:
            st.markdown("**Key Risk Drivers**")
            drivers = []
            if shipping_delay_gap > 0:
                drivers.append(("🚨 Shipping Delay Gap", f"+{shipping_delay_gap} day(s) over schedule", "high"))
            if mode_flag >= 2:
                drivers.append(("📦 Shipping Mode", f"{inp_shipping_mode} — elevated risk", "med"))
            if region_rate > 0.6:
                drivers.append(("🌍 Regional Congestion", f"{inp_region}: {region_rate*100:.0f}% base rate", "high"))
            if inp_order_status in ['PENDING','ON_HOLD','PROCESSING']:
                drivers.append(("⏳ Order Status", f"{inp_order_status} — not yet in transit", "med"))
            if not drivers:
                drivers.append(("✅ Low Risk Profile", "All indicators within normal range", "low"))
            for driver, detail, severity in drivers:
                color = "#ff4b6e" if severity=="high" else "#ff9a3c" if severity=="med" else "#00c896"
                st.markdown(f"""
                <div style='background:#141d2e;border-left:3px solid {color};border-radius:0 6px 6px 0;
                             padding:8px 12px;margin-bottom:6px;'>
                    <div style='font-size:0.82rem;font-weight:600;color:{color};'>{driver}</div>
                    <div style='font-size:0.75rem;color:#7899bb;'>{detail}</div>
                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# TAB 3 — REGION & MODE ANALYSIS
# ═══════════════════════════════════════════════════════════════
with tab3:
    col_r1, col_r2 = st.columns(2)

    with col_r1:
        st.markdown("<div class='section-header'><h3>Risk Rate by Market</h3></div>", unsafe_allow_html=True)
        mkt_data = {'LATAM':0.5475,'Europe':0.5412,'Pacific Asia':0.5521,'USCA':0.5328,'Africa':0.5582}
        mkt_df = pd.DataFrame(list(mkt_data.items()), columns=['Market','Risk Rate'])
        mkt_df['Risk %'] = (mkt_df['Risk Rate']*100).round(1)
        mkt_df = mkt_df.sort_values('Risk %', ascending=False)
        fig = go.Figure(go.Bar(
            x=mkt_df['Market'], y=mkt_df['Risk %'],
            marker_color=['#ff4b6e' if r>=56 else '#ff9a3c' if r>=54 else '#4da6ff' for r in mkt_df['Risk %']],
            text=mkt_df['Risk %'].apply(lambda x: f"{x}%"), textposition='outside'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=300, yaxis_title="Late Delivery Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col_r2:
        st.markdown("<div class='section-header'><h3>Shipping Mode Risk Comparison</h3></div>", unsafe_allow_html=True)
        sm_df = pd.DataFrame(list(meta['shipping_mode_risk'].items()), columns=['Mode','Risk Rate'])
        sm_df['Risk %'] = (sm_df['Risk Rate']*100).round(1)
        sm_df = sm_df.sort_values('Risk %', ascending=False)
        fig = go.Figure(go.Bar(
            x=sm_df['Mode'], y=sm_df['Risk %'],
            marker_color=['#ff4b6e' if r>=0.7 else '#ff9a3c' if r>=0.4 else '#00c896' for r in sm_df['Risk Rate']],
            text=sm_df['Risk %'].apply(lambda x: f"{x}%"), textposition='outside'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=300, yaxis_title="Late Delivery Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'><h3>All Regions — Late Delivery Risk Heatmap</h3></div>", unsafe_allow_html=True)
    reg_all = pd.DataFrame(list(meta['region_risk_full'].items()), columns=['Region','Risk Rate'])
    reg_all['Risk %'] = (reg_all['Risk Rate']*100).round(1)
    reg_all = reg_all.sort_values('Risk %', ascending=False)
    fig = go.Figure(go.Bar(
        x=reg_all['Region'], y=reg_all['Risk %'],
        marker_color=['#ff4b6e' if r>=0.60 else '#ff9a3c' if r>=0.55 else '#4da6ff' for r in reg_all['Risk Rate']],
        text=reg_all['Risk %'].apply(lambda x: f"{x}%"), textposition='outside'
    ))
    fig.update_layout(**PLOTLY_TEMPLATE, height=380, xaxis_tickangle=-40, yaxis_title="Late Delivery Rate (%)")
    st.plotly_chart(fig, use_container_width=True)

    col_r3, col_r4 = st.columns(2)
    with col_r3:
        st.markdown("<div class='section-header'><h3>Customer Segment Risk</h3></div>", unsafe_allow_html=True)
        seg_df = pd.DataFrame(list(meta['segment_risk'].items()), columns=['Segment','Risk Rate'])
        seg_df['Risk %'] = (seg_df['Risk Rate']*100).round(1)
        fig = go.Figure(go.Pie(
            labels=seg_df['Segment'], values=seg_df['Risk %'], hole=0.55,
            marker_colors=['#4da6ff','#ff9a3c','#a78bfa'], textinfo='label+percent'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=280)
        st.plotly_chart(fig, use_container_width=True)

    with col_r4:
        st.markdown("<div class='section-header'><h3>Top 10 High-Risk Categories</h3></div>", unsafe_allow_html=True)
        cat_df = pd.DataFrame(list(meta['category_risk'].items()), columns=['Category','Risk Rate'])
        cat_df['Risk %'] = (cat_df['Risk Rate']*100).round(1)
        cat_df = cat_df.sort_values('Risk %', ascending=False).head(10)
        fig = go.Figure(go.Bar(
            y=cat_df['Category'], x=cat_df['Risk %'], orientation='h',
            marker_color='#ff9a3c',
            text=cat_df['Risk %'].apply(lambda x: f"{x}%"), textposition='outside'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=280, xaxis_title="Late Delivery Rate (%)")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# TAB 4 — OPERATIONS PANEL
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'><h3>⚠️ Operations Action Queue</h3><p>High-priority orders requiring immediate intervention</p></div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("🚨 Immediate Action", f"{high_risk_count:,}")
    with c2: st.metric("👁️ Monitor Closely",   f"{med_risk_count:,}")
    with c3: st.metric("✅ On Track",           f"{low_risk_count:,}")
    with c4: st.metric("⚡ Intervention Rate",  f"{high_risk_count/total*100:.1f}%")

    st.markdown("")
    high_df = fdf[fdf['risk_category']=='High Risk'].sort_values(prob_col, ascending=False)
    avail = [c for c in ['Shipping Mode','Market','Customer Segment','Order Region',
                          'Order Item Quantity','Days for shipment (scheduled)',
                          'Days for shipping (real)', prob_col,'risk_category'] if c in high_df.columns]
    show = high_df[avail].head(200).copy()
    show[prob_col] = (show[prob_col]*100).round(1).astype(str) + "%"
    show = show.rename(columns={prob_col:'Risk Score','risk_category':'Risk Level',
                                  'Days for shipment (scheduled)':'Sched Days',
                                  'Days for shipping (real)':'Actual Days',
                                  'Order Item Quantity':'Qty'})
    st.markdown(f"**Top {min(200,len(high_df)):,} high-risk orders of {len(high_df):,} total**")
    st.dataframe(show, use_container_width=True, height=360)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("<div class='section-header'><h3>Risk Distribution by Shipping Mode</h3></div>", unsafe_allow_html=True)
        dist = fdf.groupby(['Shipping Mode','risk_category']).size().reset_index(name='count')
        fig = px.bar(dist, x='Shipping Mode', y='count', color='risk_category',
                     color_discrete_map={'High Risk':'#ff4b6e','Medium Risk':'#ff9a3c','Low Risk':'#00c896'},
                     barmode='stack')
        fig.update_layout(**PLOTLY_TEMPLATE, height=280)
        st.plotly_chart(fig, use_container_width=True)

    with col_a2:
        st.markdown("<div class='section-header'><h3>Risk Distribution by Market</h3></div>", unsafe_allow_html=True)
        dist2 = fdf.groupby(['Market','risk_category']).size().reset_index(name='count')
        fig2 = px.bar(dist2, x='Market', y='count', color='risk_category',
                      color_discrete_map={'High Risk':'#ff4b6e','Medium Risk':'#ff9a3c','Low Risk':'#00c896'},
                      barmode='stack')
        fig2.update_layout(**PLOTLY_TEMPLATE, height=280)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-header'><h3>Recommended Operational Actions</h3></div>", unsafe_allow_html=True)
    act_cols = st.columns(3)
    actions = [
        ("🔴 High Risk — Immediate", "#ff4b6e",
         [f"Expedite {high_risk_count:,} flagged orders now",
          "Notify customers proactively about potential delays",
          "Consider rerouting via faster shipping channels",
          "Escalate to regional operations managers"]),
        ("🟠 Medium Risk — Monitor", "#ff9a3c",
         [f"Watch {med_risk_count:,} medium-risk shipments",
          "Schedule daily status check-ins",
          "Pre-prepare customer communication templates",
          "Review carrier performance metrics"]),
        ("🟢 Low Risk — Standard", "#00c896",
         [f"{low_risk_count:,} orders on standard track",
          "Normal SLA monitoring applies",
          "Weekly performance reviews sufficient",
          "No immediate intervention required"]),
    ]
    for col, (title, color, items) in zip(act_cols, actions):
        with col:
            items_html = "".join([f"<li style='margin-bottom:6px;font-size:0.82rem;color:#c5d8ee;'>{i}</li>" for i in items])
            st.markdown(f"""
            <div style='background:#141d2e;border:1px solid {color}40;border-top:3px solid {color};
                         border-radius:10px;padding:16px;height:200px;'>
                <div style='font-size:0.88rem;font-weight:700;color:{color};margin-bottom:10px;'>{title}</div>
                <ul style='margin:0;padding-left:16px;'>{items_html}</ul>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-header'><h3>Model Evaluation & Comparison</h3><p>Performance on 36,104 test samples (20% holdout)</p></div>", unsafe_allow_html=True)

    results = meta['results']
    perf = [{'Model': m, 'ROC-AUC': r['roc_auc'], 'Precision': r['precision'],
              'Recall': r['recall'], 'F1 Score': r['f1'],
              'Verdict': '⭐ Best' if r['roc_auc']==1.0 and m!='Logistic Regression' else '✅ Good' if r['roc_auc']>0.95 else '📊 Baseline'}
             for m, r in results.items()]
    st.dataframe(pd.DataFrame(perf).set_index('Model'), use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("<div class='section-header'><h3>Model Performance Comparison</h3></div>", unsafe_allow_html=True)
        fig = go.Figure()
        for i, (model, r) in enumerate(results.items()):
            fig.add_trace(go.Bar(
                name=model, x=['ROC-AUC','Precision','Recall','F1'],
                y=[r['roc_auc'],r['precision'],r['recall'],r['f1']],
                marker_color=['#4da6ff','#ff9a3c','#a78bfa'][i],
                text=[f"{v:.3f}" for v in [r['roc_auc'],r['precision'],r['recall'],r['f1']]],
                textposition='outside'
            ))
        # FIX: extract yaxis separately to avoid duplicate keyword conflict with PLOTLY_TEMPLATE
        template_no_yaxis = {k: v for k, v in PLOTLY_TEMPLATE.items() if k != 'yaxis'}
        fig.update_layout(**template_no_yaxis, height=320, barmode='group',
                           yaxis=dict(range=[0, 1.1], title="Score",
                                      gridcolor='#1e3a5f', linecolor='#1e3a5f', tickcolor='#7899bb'))
        st.plotly_chart(fig, use_container_width=True)

    with col_m2:
        st.markdown("<div class='section-header'><h3>XGBoost Confusion Matrix</h3></div>", unsafe_allow_html=True)
        cm = results['XGBoost']['cm']
        labels = ['On-Time (0)','Late (1)']
        fig = go.Figure(go.Heatmap(
            z=cm, x=labels, y=labels,
            colorscale=[[0,'#0f1117'],[0.5,'#1a3a6a'],[1,'#2563eb']],
            text=[[f"<b>{v:,}</b>" for v in row] for row in cm],
            texttemplate="%{text}", textfont_size=16,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>"
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=320,
                           xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True)

    col_m3, col_m4 = st.columns(2)
    with col_m3:
        st.markdown("<div class='section-header'><h3>Random Forest Feature Importance</h3></div>", unsafe_allow_html=True)
        rf_fi = pd.Series(meta['rf_fi']).sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            y=rf_fi.index.tolist(), x=(rf_fi.values*100).tolist(),
            orientation='h', marker_color='#ff9a3c',
            text=[f"{v*100:.1f}%" for v in rf_fi.values], textposition='outside'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=320, xaxis_title="Importance (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col_m4:
        st.markdown("<div class='section-header'><h3>XGBoost Feature Importance</h3></div>", unsafe_allow_html=True)
        xgb_fi = pd.Series(meta['xgb_fi']).sort_values(ascending=True)
        fig = go.Figure(go.Bar(
            y=xgb_fi.index.tolist(), x=(xgb_fi.values*100).tolist(),
            orientation='h', marker_color='#4da6ff',
            text=[f"{v*100:.1f}%" for v in xgb_fi.values], textposition='outside'
        ))
        fig.update_layout(**PLOTLY_TEMPLATE, height=320, xaxis_title="Importance (%)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'><h3>📋 Key Business Insights</h3></div>", unsafe_allow_html=True)
    ins_cols = st.columns(3)
    insights = [
        ("🔑 #1 Risk Driver", "#ff4b6e",
         "Shipping Delay Gap (actual vs scheduled days) is the most powerful predictor — accounting for 95%+ of XGBoost signal."),
        ("📦 Shipping Mode Impact", "#ff9a3c",
         "First Class carries a 95.3% late delivery rate — highest of any mode. Standard Class (38.1%) is safest. Warrants operational review."),
        ("🌍 Geographic Risk", "#4da6ff",
         "Central Africa (57.9%), Central America (54.8%), and East Africa (55.9%) are highest-risk regions. Targeted capacity planning recommended."),
    ]
    for col, (title, color, text) in zip(ins_cols, insights):
        with col:
            st.markdown(f"""
            <div style='background:#141d2e;border:1px solid {color}40;border-top:3px solid {color};
                         border-radius:10px;padding:16px;height:160px;'>
                <div style='font-size:0.88rem;font-weight:700;color:{color};margin-bottom:8px;'>{title}</div>
                <div style='font-size:0.8rem;color:#aac0d0;line-height:1.5;'>{text}</div>
            </div>""", unsafe_allow_html=True)
