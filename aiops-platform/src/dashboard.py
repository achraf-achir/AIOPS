import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="AIOps Platform | DXC x OCP Group",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #F7F8FA !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1628 0%, #0D1F3C 100%) !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: #B8C5D6 !important; }
[data-testid="stSidebar"] .stRadio label { color: #8EA3BC !important; font-size: 13px !important; }
[data-testid="stSidebar"] hr { border-color: #1E3A5F !important; }
.main .block-container { padding: 0 2rem 2rem 2rem !important; max-width: 100% !important; }
.topbar {
    background: #FFFFFF;
    border-bottom: 1px solid #E8ECF0;
    padding: 0 32px;
    height: 64px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: -1rem -2rem 24px -2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.topbar-left { display: flex; align-items: center; gap: 24px; }
.topbar-logo-dxc { font-size: 22px; font-weight: 800; color: #DA1F3C; letter-spacing: -0.5px; }
.topbar-divider { width: 1px; height: 28px; background: #E8ECF0; }
.topbar-logo-ocp { font-size: 14px; font-weight: 700; color: #00875A; letter-spacing: 0.5px; }
.topbar-title { font-size: 15px; font-weight: 600; color: #1A2B42; }
.status-dot {
    width: 8px; height: 8px; background: #00C853;
    border-radius: 50%; display: inline-block;
    margin-right: 6px; animation: pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
.status-text { font-size: 12px; color: #5A7A9A; font-weight: 500; }
.hero {
    background: linear-gradient(135deg, #0A1628 0%, #0D2B5E 50%, #0A3D6B 100%);
    border-radius: 16px;
    padding: 40px 48px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-badge-row { display: flex; gap: 10px; margin-bottom: 20px; }
.hero-badge {
    padding: 4px 12px; border-radius: 4px;
    font-size: 11px; font-weight: 700;
    letter-spacing: 1.2px; text-transform: uppercase;
}
.badge-dxc { background: #DA1F3C; color: #FFFFFF; }
.badge-ocp { background: #00875A; color: #FFFFFF; }
.badge-ai { background: rgba(255,255,255,0.1); color: rgba(255,255,255,0.8); border: 1px solid rgba(255,255,255,0.2); }
.hero h1 { color: #FFFFFF; font-size: 28px; font-weight: 800; margin: 0 0 10px 0; letter-spacing: -0.8px; line-height: 1.2; }
.hero p { color: rgba(255,255,255,0.6); font-size: 14px; margin: 0; }
.hero-stats { display: flex; gap: 32px; margin-top: 28px; padding-top: 24px; border-top: 1px solid rgba(255,255,255,0.1); }
.hero-stat-value { font-size: 24px; font-weight: 700; color: #FFFFFF; }
.hero-stat-label { font-size: 11px; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing: 0.8px; margin-top: 2px; }
.kpi-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; margin-bottom: 24px; }
.kpi-card {
    background: #FFFFFF; border-radius: 12px; padding: 22px 24px;
    border: 1px solid #EDF0F4; box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    position: relative; overflow: hidden;
}
.kpi-card::before { content:''; position:absolute; top:0; left:0; right:0; height:3px; }
.kpi-card.navy::before  { background: #0A1628; }
.kpi-card.red::before   { background: #DA1F3C; }
.kpi-card.green::before { background: #00875A; }
.kpi-card.amber::before { background: #F59E0B; }
.kpi-card.blue::before  { background: #2563EB; }
.kpi-icon { width:40px; height:40px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:18px; margin-bottom:14px; }
.kpi-icon.navy  { background: #EEF0F5; }
.kpi-icon.red   { background: #FEF2F4; }
.kpi-icon.green { background: #ECFDF5; }
.kpi-icon.amber { background: #FFFBEB; }
.kpi-label { font-size:11px; font-weight:600; color:#8A9BB0; text-transform:uppercase; letter-spacing:0.9px; margin-bottom:6px; }
.kpi-value { font-size:28px; font-weight:800; color:#0A1628; line-height:1; margin-bottom:6px; }
.kpi-sub { font-size:12px; color:#9AAABB; }
.sec-header { font-size:13px; font-weight:700; color:#4A6080; text-transform:uppercase; letter-spacing:1px; padding-bottom:12px; border-bottom:2px solid #EDF0F4; margin-bottom:16px; }
.card { background:#FFFFFF; border-radius:12px; padding:22px; border:1px solid #EDF0F4; box-shadow:0 2px 12px rgba(0,0,0,0.04); margin-bottom:16px; }
.alert-danger { background:linear-gradient(135deg,#FEF2F4,#FFF5F7); border:1px solid #FECDD3; border-left:5px solid #DA1F3C; border-radius:0 10px 10px 0; padding:18px 22px; margin:16px 0; }
.alert-danger-title { font-size:15px; font-weight:700; color:#9B1C2E; margin-bottom:4px; }
.alert-danger-sub { font-size:13px; color:#C02D42; }
.alert-success { background:linear-gradient(135deg,#ECFDF5,#F0FDF7); border:1px solid #A7F3D0; border-left:5px solid #00875A; border-radius:0 10px 10px 0; padding:18px 22px; margin:16px 0; }
.alert-success-title { font-size:15px; font-weight:700; color:#065F46; margin-bottom:4px; }
.alert-success-sub { font-size:13px; color:#047857; }
.info-row { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:20px; }
.info-chip { background:#F1F5F9; border:1px solid #E2E8F0; border-radius:20px; padding:4px 12px; font-size:12px; color:#475569; font-weight:500; }
.cluster-card { background:#FFFFFF; border-radius:12px; padding:20px; border:1px solid #EDF0F4; box-shadow:0 2px 8px rgba(0,0,0,0.04); border-top:4px solid; text-align:center; }
.cluster-num { font-size:11px; font-weight:700; color:#8A9BB0; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px; }
.cluster-val { font-size:28px; font-weight:800; color:#0A1628; margin-bottom:4px; }
.cluster-sub { font-size:11px; color:#9AAABB; }
[data-testid="stDataFrame"] { border-radius:10px !important; border:1px solid #EDF0F4 !important; }
.stTextArea textarea { background:#FFFFFF !important; border:1.5px solid #DDE3EC !important; border-radius:8px !important; font-size:14px !important; color:#0A1628 !important; }
.stFormSubmitButton > button {
    background: linear-gradient(135deg,#0A1628,#0D2B5E) !important;
    color: #FFFFFF !important; border: none !important;
    border-radius: 10px !important; font-weight: 700 !important;
    font-size: 14px !important; padding: 14px 0 !important;
    letter-spacing: 0.5px !important;
}
.stFormSubmitButton > button:hover { background: linear-gradient(135deg,#DA1F3C,#B01830) !important; }
[data-testid="metric-container"] { background:#FFFFFF; border-radius:10px; padding:16px 20px; border:1px solid #EDF0F4; }
.footer { text-align:center; color:#94A3B8; font-size:12px; padding:32px 0 8px; border-top:1px solid #EDF0F4; margin-top:48px; }
</style>
""", unsafe_allow_html=True)

C = dict(
    navy='#0A1628', red='#DA1F3C', green='#00875A',
    blue='#2563EB', amber='#F59E0B', gray='#8A9BB0',
    white='#FFFFFF', border='#EDF0F4'
)

def CL(height=300, **kw):
    base = dict(
        font=dict(family='Inter', size=12, color='#334155'),
        paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        margin=dict(t=20, b=20, l=8, r=8),
        xaxis=dict(showgrid=True, gridcolor='#F1F5F9',
                   linecolor='#E2E8F0', tickfont=dict(size=11, color='#8A9BB0')),
        yaxis=dict(showgrid=True, gridcolor='#F1F5F9',
                   linecolor='#E2E8F0', tickfont=dict(size=11, color='#8A9BB0')),
        height=height
    )
    base.update(kw)
    return base

@st.cache_data
def load_data():
    df     = pd.read_csv('data/dataset_with_clusters.csv')
    df_raw = pd.read_csv('data/ITSM_Dataset.csv')
    return df, df_raw

@st.cache_resource
def load_models():
    with open('models/anomaly_classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    return clf, tfidf

df, df_raw = load_data()
clf, tfidf = load_models()

with st.sidebar:
    st.markdown("""
    <div style="padding:24px 0 8px 0;text-align:center">
        <div style="font-size:20px;font-weight:800;color:#FFFFFF">⚡ AIOps</div>
        <div style="font-size:11px;color:#4A6080;text-transform:uppercase;letter-spacing:1px;margin-top:2px">Intelligent Platform</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("", [
        "Overview", "Anomaly Detection",
        "Incident Clustering", "Live Ticket Scorer"
    ], label_visibility="collapsed")
    st.markdown("---")
    n_total   = len(df)
    n_anomaly = int(df['is_anomaly'].sum())
    st.markdown(f"""
    <div style="display:flex;flex-direction:column;gap:10px">
        <div style="background:rgba(255,255,255,0.05);border-radius:8px;padding:10px 14px;border:1px solid #1E3A5F">
            <div style="font-size:11px;color:#4A6080;margin-bottom:3px">Total Tickets</div>
            <div style="font-size:20px;font-weight:700;color:#FFFFFF">{n_total:,}</div>
        </div>
        <div style="background:rgba(218,31,60,0.1);border-radius:8px;padding:10px 14px;border:1px solid rgba(218,31,60,0.2)">
            <div style="font-size:11px;color:#F87171;margin-bottom:3px">Anomalies</div>
            <div style="font-size:20px;font-weight:700;color:#FCA5A5">{n_anomaly:,}</div>
        </div>
        <div style="background:rgba(0,135,90,0.1);border-radius:8px;padding:10px 14px;border:1px solid rgba(0,135,90,0.2)">
            <div style="font-size:11px;color:#34D399;margin-bottom:3px">Model AUC</div>
            <div style="font-size:20px;font-weight:700;color:#6EE7B7">0.9428</div>
        </div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;color:#2A4060;line-height:1.8">
        DXC Technology<br>OCP Group · Digital Corner<br>Khouribga · 2026
    </div>""", unsafe_allow_html=True)

st.markdown("""
<div class="topbar">
    <div class="topbar-left">
        <span class="topbar-logo-dxc">DXC</span>
        <div class="topbar-divider"></div>
        <span class="topbar-logo-ocp">OCP GROUP</span>
        <div class="topbar-divider"></div>
        <span class="topbar-title">AIOps Incident Management Platform</span>
    </div>
    <div style="display:flex;align-items:center;gap:8px">
        <span class="status-dot"></span>
        <span class="status-text">System Operational · Models Loaded</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
if page == "Overview":

    total      = len(df)
    n_anom     = int(df['is_anomaly'].sum())
    avg_normal = df[df['is_anomaly']==0]['resolution_duration_hrs'].replace(-1,np.nan).mean()
    avg_anom   = df[df['is_anomaly']==1]['resolution_duration_hrs'].replace(-1,np.nan).mean()
    ratio      = avg_anom / avg_normal if avg_normal else 0

    st.markdown(f"""
    <div class="hero">
        <div class="hero-badge-row">
            <span class="hero-badge badge-dxc">DXC Technology</span>
            <span class="hero-badge badge-ocp">OCP Group</span>
            <span class="hero-badge badge-ai">AI · ML · Big Data</span>
        </div>
        <h1>Intelligent IT Incident<br>Management Platform</h1>
        <p>Proactive anomaly detection · Automated incident clustering · Real-time risk scoring · Internship 2026</p>
        <div class="hero-stats">
            <div><div class="hero-stat-value">{total:,}</div><div class="hero-stat-label">Tickets Analyzed</div></div>
            <div><div class="hero-stat-value">{n_anom:,}</div><div class="hero-stat-label">Anomalies Detected</div></div>
            <div><div class="hero-stat-value">0.9428</div><div class="hero-stat-label">Model ROC-AUC</div></div>
            <div><div class="hero-stat-value">{ratio:.0f}x</div><div class="hero-stat-label">Anomaly Delay Factor</div></div>
            <div><div class="hero-stat-value">96.2%</div><div class="hero-stat-label">Classifier Accuracy</div></div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card navy">
            <div class="kpi-icon navy">🎫</div>
            <div class="kpi-label">Total Tickets</div>
            <div class="kpi-value">{total:,}</div>
            <div class="kpi-sub">ITSM dataset · OCP infrastructure</div>
        </div>
        <div class="kpi-card red">
            <div class="kpi-icon red">⚠️</div>
            <div class="kpi-label">Anomalies Detected</div>
            <div class="kpi-value">{n_anom:,}</div>
            <div class="kpi-sub">{n_anom/total*100:.1f}% of all tickets flagged</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-icon green">✅</div>
            <div class="kpi-label">Classifier Accuracy</div>
            <div class="kpi-value">96.2%</div>
            <div class="kpi-sub">ROC-AUC score: 0.9428</div>
        </div>
        <div class="kpi-card amber">
            <div class="kpi-icon amber">⏱️</div>
            <div class="kpi-label">Anomaly Delay</div>
            <div class="kpi-value">{ratio:.0f}x</div>
            <div class="kpi-sub">Longer vs normal · {avg_anom:.0f}h vs {avg_normal:.1f}h</div>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Priority Distribution</div>', unsafe_allow_html=True)
        pm = {0:'Low', 1:'Medium', 2:'High', 3:'Critical'}
        pc = df['priority_label'].map(pm).value_counts()
        fig = go.Figure(go.Pie(
            labels=pc.index, values=pc.values, hole=0.62,
            marker=dict(colors=[C['green'],C['blue'],C['amber'],C['red']],
                        line=dict(color='white', width=2)),
            textfont=dict(size=12, color='white'),
            hovertemplate='<b>%{label}</b><br>%{value:,} tickets · %{percent}<extra></extra>'
        ))
        fig.update_layout(
            height=280, showlegend=True,
            font=dict(family='Inter', size=12, color='#334155'),
            paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
            margin=dict(t=20, b=20, l=8, r=8),
            legend=dict(orientation='h', y=-0.15, x=0.5,
                        xanchor='center', font=dict(size=12)),
            annotations=[dict(text=f'<b>{total//1000}K</b><br>tickets',
                              x=0.5, y=0.5,
                              font=dict(size=14, color=C['navy']),
                              showarrow=False)]
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Ticket Volume by Hour</div>', unsafe_allow_html=True)
        hd = df.groupby('created_hour').agg(
            Total=('is_anomaly','count'),
            Anomalies=('is_anomaly','sum')
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=hd['created_hour'], y=hd['Total'],
                             name='Normal', marker_color='#BFDBFE', opacity=0.9))
        fig.add_trace(go.Bar(x=hd['created_hour'], y=hd['Anomalies'],
                             name='Anomaly', marker_color=C['red'], opacity=0.9))
        fig.update_layout(
            **CL(height=280, barmode='overlay',
                 xaxis_title='Hour of Day', yaxis_title='Tickets'),
            legend=dict(orientation='h', y=1.1, font=dict(size=12))
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Ticket Source Channel</div>', unsafe_allow_html=True)
        src_cols = [c for c in df.columns if c.startswith('Source_')]
        src = df[src_cols].sum().sort_values()
        src.index = [c.replace('Source_','') for c in src.index]
        fig = go.Figure(go.Bar(
            x=src.values, y=src.index, orientation='h',
            marker=dict(color=list(range(len(src))),
                        colorscale=[[0,'#DBEAFE'],[1,C['blue']]], showscale=False),
            text=[f'{v:,}' for v in src.values], textposition='outside',
            textfont=dict(size=11, color=C['navy'])
        ))
        fig.update_layout(**CL(height=220, xaxis_title='Tickets'))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Agent Group Workload</div>', unsafe_allow_html=True)
        ag_cols = [c for c in df.columns if c.startswith('Agent Group_')]
        ag = df[ag_cols].sum().sort_values()
        ag.index = [c.replace('Agent Group_','') for c in ag.index]
        fig = go.Figure(go.Bar(
            x=ag.values, y=ag.index, orientation='h',
            marker=dict(color=list(range(len(ag))),
                        colorscale=[[0,'#D1FAE5'],[1,C['green']]], showscale=False),
            text=[f'{v:,}' for v in ag.values], textposition='outside',
            textfont=dict(size=11, color=C['navy'])
        ))
        fig.update_layout(**CL(height=220, xaxis_title='Tickets'))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
elif page == "Anomaly Detection":

    st.markdown("""
    <div class="hero" style="padding:28px 40px">
        <div class="hero-badge-row">
            <span class="hero-badge badge-dxc">Model 1</span>
            <span class="hero-badge badge-ai">Isolation Forest</span>
        </div>
        <h1 style="font-size:24px">Anomaly Detection Engine</h1>
        <p>Unsupervised learning model trained on 100,000 IT tickets to identify
           statistically abnormal incidents requiring immediate attention.</p>
    </div>""", unsafe_allow_html=True)

    normal_res = df[df['is_anomaly']==0]['resolution_duration_hrs'].replace(-1,np.nan).mean()
    anom_res   = df[df['is_anomaly']==1]['resolution_duration_hrs'].replace(-1,np.nan).mean()

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card blue">
            <div class="kpi-label">Normal Avg Resolution</div>
            <div class="kpi-value">{normal_res:.1f}h</div>
            <div class="kpi-sub">Standard handling time</div>
        </div>
        <div class="kpi-card red">
            <div class="kpi-label">Anomaly Avg Resolution</div>
            <div class="kpi-value">{anom_res:.0f}h</div>
            <div class="kpi-sub">{anom_res/normal_res:.0f}x longer than normal</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-label">Anomalies Caught</div>
            <div class="kpi-value">866/1K</div>
            <div class="kpi-sub">86.6% recall rate</div>
        </div>
        <div class="kpi-card amber">
            <div class="kpi-label">False Alarm Rate</div>
            <div class="kpi-value">3.3%</div>
            <div class="kpi-sub">623 false positives per 19,000</div>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Anomaly Score Distribution</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[df['is_anomaly']==0]['anomaly_score'],
            name='Normal', nbinsx=60, marker_color='#BFDBFE', opacity=0.85))
        fig.add_trace(go.Histogram(
            x=df[df['is_anomaly']==1]['anomaly_score'],
            name='Anomaly', nbinsx=60, marker_color=C['red'], opacity=0.9))
        fig.add_vline(x=0, line_dash="dash", line_color=C['amber'], line_width=2,
                      annotation_text="Decision boundary",
                      annotation_font=dict(size=11, color=C['amber']))
        fig.update_layout(
            **CL(height=300, barmode='overlay',
                 xaxis_title='Anomaly Score', yaxis_title='Count'),
            legend=dict(orientation='h', y=1.1, font=dict(size=12))
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Resolution Time: Normal vs Anomaly</div>', unsafe_allow_html=True)
        plot_df = df[
            (df['resolution_duration_hrs']>0) &
            (df['resolution_duration_hrs']<1500)
        ].copy()
        plot_df['Type'] = plot_df['is_anomaly'].map({0:'Normal', 1:'Anomaly'})
        fig = px.box(plot_df, x='Type', y='resolution_duration_hrs',
                     color='Type',
                     color_discrete_map={'Normal':C['blue'], 'Anomaly':C['red']},
                     points=False)
        fig.update_layout(**CL(height=300, yaxis_title='Resolution Time (hrs)',
                               xaxis_title=''), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="sec-header">Top 20 Most Critical Anomalous Tickets</div>', unsafe_allow_html=True)
    top = df[df['is_anomaly']==1].nsmallest(20,'anomaly_score')[[
        'anomaly_score','resolution_duration_hrs',
        'response_duration_hrs','created_hour','cluster'
    ]].round(2).reset_index(drop=True)
    top.columns = ['Anomaly Score','Resolution (hrs)','Response (hrs)','Hour Created','Cluster']
    st.dataframe(top, use_container_width=True, height=260, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
elif page == "Incident Clustering":

    st.markdown("""
    <div class="hero" style="padding:28px 40px">
        <div class="hero-badge-row">
            <span class="hero-badge badge-ocp">Model 2</span>
            <span class="hero-badge badge-ai">K-Means · k=4</span>
        </div>
        <h1 style="font-size:24px">Incident Clustering Engine</h1>
        <p>Unsupervised grouping of 100,000 tickets into 4 behavioral clusters —
           automatically separating critical anomalies from routine operations.</p>
    </div>""", unsafe_allow_html=True)

    cluster_meta = {
        0: ('Critical Anomaly Group', C['red'],   '#DA1F3C'),
        1: ('Fast Resolution Group',  C['green'], '#00875A'),
        2: ('Unresolved Group A',     C['blue'],  '#2563EB'),
        3: ('Unresolved Group B',     C['amber'], '#F59E0B'),
    }

    cols = st.columns(4)
    for i in range(4):
        label, color, border = cluster_meta[i]
        count = len(df[df['cluster']==i])
        rate  = df[df['cluster']==i]['is_anomaly'].mean()*100
        with cols[i]:
            st.markdown(f"""
            <div class="cluster-card" style="border-top-color:{border}">
                <div class="cluster-num">Cluster {i}</div>
                <div class="cluster-val">{count:,}</div>
                <div class="cluster-sub">{label}</div>
                <div style="margin-top:8px;font-size:12px;font-weight:600;color:{border}">{rate:.0f}% anomaly rate</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Cluster Size Comparison</div>', unsafe_allow_html=True)
        counts = df['cluster'].value_counts().sort_index()
        fig = go.Figure(go.Bar(
            x=[cluster_meta[i][0] for i in counts.index],
            y=counts.values,
            marker_color=[cluster_meta[i][1] for i in counts.index], opacity=0.9,
            text=[f'{v:,}' for v in counts.values], textposition='outside',
            textfont=dict(size=12, color=C['navy'])
        ))
        fig.update_layout(**CL(height=300, yaxis_title='Number of Tickets'))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Anomaly Rate per Cluster (%)</div>', unsafe_allow_html=True)
        rates = (df.groupby('cluster')['is_anomaly'].mean()*100).sort_index()
        fig = go.Figure(go.Bar(
            x=[cluster_meta[i][0] for i in rates.index],
            y=rates.values.round(1),
            marker_color=[cluster_meta[i][1] for i in rates.index], opacity=0.9,
            text=[f'{v:.1f}%' for v in rates.values], textposition='outside',
            textfont=dict(size=12, color=C['navy'])
        ))
        fig.update_layout(**CL(height=300, yaxis_title='Anomaly Rate (%)'))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="sec-header">Cluster Summary Report</div>', unsafe_allow_html=True)
    rows = []
    for i in range(4):
        cdf = df[df['cluster']==i]
        res = cdf['resolution_duration_hrs'].replace(-1,np.nan).mean()
        rows.append({
            'Cluster': f'Cluster {i}',
            'Label': cluster_meta[i][0],
            'Tickets': f"{len(cdf):,}",
            'Anomaly Rate': f"{cdf['is_anomaly'].mean()*100:.1f}%",
            'Avg Resolution': f"{res:.1f} hrs" if not np.isnan(res) else "N/A",
            'Risk Level': 'CRITICAL' if i==0 else ('LOW' if i==1 else 'MEDIUM')
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True,
                 hide_index=True, height=180)
    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
elif page == "Live Ticket Scorer":

    st.markdown("""
    <div class="hero" style="padding:28px 40px">
        <div class="hero-badge-row">
            <span class="hero-badge badge-dxc">Model 3</span>
            <span class="hero-badge badge-ai">Random Forest · Real-Time</span>
        </div>
        <h1 style="font-size:24px">Live Ticket Risk Scorer</h1>
        <p>Submit a new IT incident ticket and receive an instant AI-powered
           anomaly risk assessment — 96.2% accuracy · sub-second response.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-row">
        <span class="info-chip">⚡ Real-time prediction</span>
        <span class="info-chip">🎯 ROC-AUC: 0.9428</span>
        <span class="info-chip">🔍 86.6% anomaly recall</span>
        <span class="info-chip">✅ 96.2% accuracy</span>
    </div>""", unsafe_allow_html=True)

    with st.form("scorer_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Timing**")
            hour  = st.slider("Hour created", 0, 23, 14)
            day   = st.selectbox("Day of week", [
                "Monday","Tuesday","Wednesday",
                "Thursday","Friday","Saturday","Sunday"])
            month = st.selectbox("Month", [
                "January","February","March","April","May","June",
                "July","August","September","October","November","December"])
        with col2:
            st.markdown("**Classification**")
            source  = st.selectbox("Source", ["Chat","Email","Phone","Portal"])
            status  = st.selectbox("Status", ["New","Open","In Progress","Resolved","Closed"])
            product = st.selectbox("Product Group", ["Hardware","Software","Network","Cloud"])
        with col3:
            st.markdown("**Assignment**")
            agent = st.selectbox("Agent Group", [
                "IT Support","Network Ops","Development",
                "Security","Customer Service"])
            topic = st.selectbox("Topic", [
                "General Inquiry","Technical Issue",
                "Service Request","Incident","Change Request"])

        description = st.text_area(
            "Incident Description",
            placeholder="Describe the incident — e.g. 'Database server unreachable, "
                        "connection timeout on port 5432, all production services affected...'",
            height=110)
        submitted = st.form_submit_button("Analyze Ticket Risk →", use_container_width=True)

    if submitted:
        if not description.strip():
            st.warning("Please enter an incident description.")
        else:
            day_map   = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,
                         "Friday":4,"Saturday":5,"Sunday":6}
            month_map = {"January":1,"February":2,"March":3,"April":4,
                         "May":5,"June":6,"July":7,"August":8,
                         "September":9,"October":10,"November":11,"December":12}

            onehot_cols = [c for c in df.columns if any(
                c.startswith(p) for p in
                ['Status_','Source_','Topic_','Agent Group_','Product group_'])]
            row = {col: 0 for col in onehot_cols}
            for key in [f'Source_{source}', f'Status_{status}',
                        f'Product group_{product}',
                        f'Agent Group_{agent}', f'Topic_{topic}']:
                if key in row: row[key] = 1

            row['created_hour']      = hour
            row['created_dayofweek'] = day_map[day]
            row['created_month']     = month_map[month]

            feat_cols = ['created_hour','created_dayofweek','created_month'] + onehot_cols
            X_s  = csr_matrix(pd.DataFrame([row])[feat_cols].values.astype(float))
            X_t  = tfidf.transform([description])
            X_in = hstack([X_s, X_t])

            pred  = clf.predict(X_in)[0]
            proba = clf.predict_proba(X_in)[0]
            risk  = proba[1] * 100

            if pred == 1:
                st.markdown(f"""
                <div class="alert-danger">
                    <div class="alert-danger-title">⚠️ ANOMALY DETECTED — Immediate Escalation Required</div>
                    <div class="alert-danger-sub">Risk Score: <b>{risk:.1f}%</b> · Escalate to Level 2 support immediately.</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-success">
                    <div class="alert-success-title">✅ NORMAL TICKET — Standard SLA Handling</div>
                    <div class="alert-success-sub">Risk Score: <b>{risk:.1f}%</b> · Route to standard queue.</div>
                </div>""", unsafe_allow_html=True)

            col1, col2 = st.columns([3,2])
            with col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk,
                    number={'suffix':'%','font':{'size':52,'color':C['navy'],'family':'Inter'}},
                    title={'text':'Anomaly Risk Score','font':{'size':14,'color':C['gray'],'family':'Inter'}},
                    gauge={
                        'axis':{'range':[0,100],'tickwidth':1,'tickcolor':C['border'],
                                'tickfont':{'size':11,'color':C['gray']}},
                        'bar':{'color':C['red'] if pred==1 else C['green'],'thickness':0.2},
                        'bgcolor':'white','borderwidth':0,
                        'steps':[
                            {'range':[0,30],'color':'#F0FDF4'},
                            {'range':[30,65],'color':'#FFFBEB'},
                            {'range':[65,100],'color':'#FEF2F4'}],
                        'threshold':{'line':{'color':C['navy'],'width':2},'thickness':0.75,'value':50}
                    }
                ))
                fig.update_layout(paper_bgcolor='white', height=300,
                                  margin=dict(t=60,b=20,l=40,r=40),
                                  font=dict(family='Inter'))
                st.plotly_chart(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="sec-header">Score Breakdown</div>', unsafe_allow_html=True)
                st.metric("Anomaly Probability", f"{risk:.1f}%")
                st.metric("Normal Probability",  f"{proba[0]*100:.1f}%")
                st.metric("Decision", "ANOMALY" if pred==1 else "NORMAL")
                action = ("Escalate to L2. Senior review required."
                          if pred==1 else "Route to standard queue. Normal SLA applies.")
                st.markdown(f"""
                <div style="margin-top:14px;padding:14px;background:#F8FAFC;
                     border-radius:8px;border:1px solid #EDF0F4;
                     font-size:13px;color:#334155;line-height:1.6">
                    <b style="color:{C['navy']}">Recommended Action</b><br>{action}
                </div>""", unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <b>AIOps Intelligent Incident Management Platform</b><br>
    Achraf Achir · DXC Technology x OCP Group Digital Corner · Khouribga, Morocco · Internship 2026<br>
    <span style="color:#CBD5E1">Isolation Forest · K-Means Clustering · Random Forest · Python 3.12 · Streamlit</span>
</div>
""", unsafe_allow_html=True)