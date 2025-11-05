#!/usr/bin/env python3
"""
STREAMLIT DASHBOARD - REAL-TIME ANOMALY DETECTION (UPDATED v7.0)
- Uses the exact thresholds you provided
- Blue line + bubbles for normal readings (lines+markers)
- Red diamonds for per-sensor anomalies (overlaid)
- Timeline shows blue line + markers and red diamonds for anomalies
- Pop-up alert when ANY anomaly is observed (tries st.toast, falls back to st.error)
Author: Vishnu Priya P (updated)
Date: 2025-11
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import sqlite3
from datetime import datetime
import time
import os

st.set_page_config(
    page_title="Anomaly Detection Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_PATH = "./sensor_data.db"
REFRESH_INTERVAL = 2
TIME_WINDOW = 60

# ---------- UPDATED THRESHOLDS (exact values from your message) ----------
THRESHOLDS = {
    "anomaly_score_thresh": 0.40,   # CRITICAL change
    "ldr": {"min": 235, "max": 245},                # Normal: 235-245 (Anomaly: <235)
    "force": {"min": 233, "max": 235},              # Normal: 233-235 (Anomaly: <233 or >235)
    "force_anom_low": 233,                          # <233 -> anomaly
    "gas": {"min": 40, "max": 70},                  # Normal: 40-70 (Anomaly: >=80)
    "gas_anom_high": 80,                            # >=80 -> anomaly
    "temperature": {"min": 22, "max": 32},          # Normal: 22-32 (Anomaly: <18 or >34)
    "temp_anom_low": 18,
    "temp_anom_high": 34,                           # IMPORTANT change from 38 -> 34
    "humidity": {"min": 50, "max": 85},             # Normal: 50-85% (Anomaly: <35 or >=90)
    "hum_anom_low": 35,
    "hum_anom_high": 90
}

# ---------------- DATABASE HELPERS ----------------

def get_db_connection():
    if not os.path.exists(DB_PATH):
        return None
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn

def get_recent_readings(conn, minutes=TIME_WINDOW):
    """
    Pull recent readings. Select anomaly_score if present so we can apply score threshold.
    """
    query = f"""
        SELECT 
            id, timestamp, ldr, force, gas, temperature, humidity,
            is_anomaly, triggers, anomaly_score,
            ldr_anomaly, force_anomaly, gas_anomaly, temp_anomaly, humidity_anomaly
        FROM sensor_readings
        WHERE timestamp >= datetime('now', '-{minutes} minutes')
        ORDER BY timestamp ASC
    """
    df = pd.read_sql_query(query, conn)
    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# ---------------- THRESHOLD-BASED ANOMALY RECOMPUTATION ----------------

def apply_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute per-sensor anomaly flags and overall is_anomaly using the updated thresholds.
    Do this in-memory for visuals (DB remains untouched).
    """
    if df.empty:
        return df

    # Ensure numeric columns
    for col in ['ldr', 'force', 'gas', 'temperature', 'humidity', 'anomaly_score']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # default flags
    df['ldr_anomaly'] = 0
    df['force_anomaly'] = 0
    df['gas_anomaly'] = 0
    df['temp_anomaly'] = 0
    df['humidity_anomaly'] = 0

    # LDR anomaly: <235
    df.loc[df['ldr'].notna() & (df['ldr'] < THRESHOLDS['ldr']['min']), 'ldr_anomaly'] = 1

    # Force anomaly: <233 or >235
    df.loc[df['force'].notna() & (df['force'] < THRESHOLDS['force_anom_low']), 'force_anomaly'] = 1
    df.loc[df['force'].notna() & (df['force'] > THRESHOLDS['force']['max']), 'force_anomaly'] = 1

    # Gas anomaly: >=80
    df.loc[df['gas'].notna() & (df['gas'] >= THRESHOLDS['gas_anom_high']), 'gas_anomaly'] = 1

    # Temperature anomaly: <18 or >34
    df.loc[df['temperature'].notna() & (df['temperature'] < THRESHOLDS['temp_anom_low']), 'temp_anomaly'] = 1
    df.loc[df['temperature'].notna() & (df['temperature'] > THRESHOLDS['temp_anom_high']), 'temp_anomaly'] = 1

    # Humidity anomaly: <35 or >=90
    df.loc[df['humidity'].notna() & (df['humidity'] < THRESHOLDS['hum_anom_low']), 'humidity_anomaly'] = 1
    df.loc[df['humidity'].notna() & (df['humidity'] >= THRESHOLDS['hum_anom_high']), 'humidity_anomaly'] = 1

    # Combine: is_anomaly = 1 if any per-sensor anomaly OR anomaly_score >= 0.40
    df['is_anomaly_computed'] = df[['ldr_anomaly', 'force_anomaly', 'gas_anomaly', 'temp_anomaly', 'humidity_anomaly']].sum(axis=1) > 0

    if 'anomaly_score' in df.columns:
        df['is_score_anomaly'] = df['anomaly_score'].notna() & (df['anomaly_score'] >= THRESHOLDS['anomaly_score_thresh'])
    else:
        df['is_score_anomaly'] = False

    df['is_anomaly'] = ((df['is_anomaly_computed']) | (df['is_score_anomaly'])).astype(int)

    # Build human-readable triggers
    def build_triggers(row):
        t = []
        if row['ldr_anomaly'] == 1: t.append('LDR')
        if row['force_anomaly'] == 1: t.append('Force')
        if row['gas_anomaly'] == 1: t.append('Gas')
        if row['temp_anomaly'] == 1: t.append('Temp')
        if row['humidity_anomaly'] == 1: t.append('Humidity')
        if len(t) == 0 and row.get('is_score_anomaly', False):
            return 'AnomalyScore'
        return ', '.join(t) if t else ''

    df['triggers'] = df.apply(build_triggers, axis=1)

    # cast to ints for consistency
    for c in ['ldr_anomaly', 'force_anomaly', 'gas_anomaly', 'temp_anomaly', 'humidity_anomaly', 'is_anomaly']:
        df[c] = df[c].astype(int)

    return df

# ---------------- PLOTTING HELPERS ----------------

def plot_sensor_with_anomalies(df, sensor_name, sensor_col):
    """
    Blue line + bubbles (markers) for all observations, red diamonds for that sensor's anomalies only.
    """
    if df.empty:
        return None

    anomaly_col_map = {
        'ldr': 'ldr_anomaly',
        'force': 'force_anomaly',
        'gas': 'gas_anomaly',
        'temperature': 'temp_anomaly',
        'humidity': 'humidity_anomaly'
    }
    anomaly_col = anomaly_col_map.get(sensor_col, 'is_anomaly')

    fig = go.Figure()

    # BLUE LINE + BUBBLES for all readings (markers show observed points)
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df[sensor_col],
        mode='lines+markers',
        name='Normal Trend',
        line=dict(color='#3498db', width=2),
        marker=dict(symbol='circle', size=6, opacity=0.9),
        hovertemplate='<b>%{x}</b><br>' + sensor_name + ': %{y}<extra></extra>'
    ))

    # RED DIAMONDS for anomalies of this sensor only (overlay)
    if anomaly_col in df.columns:
        anomalies = df[df[anomaly_col] == 1]
    else:
        anomalies = df[df['is_anomaly'] == 1]

    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies['timestamp'],
            y=anomalies[sensor_col],
            mode='markers',
            name='Anomaly',
            marker=dict(
                color='#e74c3c',
                size=12,
                symbol='diamond',
                line=dict(color='#c0392b', width=2)
            ),
            hovertemplate='<b>🔴 ANOMALY</b><br>%{x}<br>' + sensor_name + ': %{y}<br>Trigger: %{text}<extra></extra>',
            text=anomalies['triggers']
        ))

    fig.update_layout(
        title=f'{sensor_name} - Normal (Blue Line + Bubbles) vs Anomalies (Red Diamonds)',
        xaxis_title='Timestamp',
        yaxis_title=f'{sensor_name} Value',
        hovermode='x unified',
        height=400,
        template='plotly_dark',
        margin=dict(l=50, r=50, t=50, b=50),
        plot_bgcolor='#111111',
        paper_bgcolor='#0e1117'
    )

    return fig

def plot_anomaly_timeline(df):
    """
    Timeline: blue line + markers (sequence) with red diamonds for anomaly sequence positions.
    """
    if df.empty:
        return None

    df_sorted = df.sort_values('timestamp').reset_index(drop=True)
    df_sorted['seq'] = df_sorted.index

    fig = go.Figure()
    # Blue timeline with markers
    fig.add_trace(go.Scatter(
        x=df_sorted['timestamp'],
        y=df_sorted['seq'],
        mode='lines+markers',
        name='Timeline',
        line=dict(color='#3498db', width=2),
        marker=dict(symbol='circle', size=6),
        hovertemplate='<b>%{x}</b><extra></extra>'
    ))

    anomalies = df_sorted[df_sorted['is_anomaly'] == 1]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies['timestamp'],
            y=anomalies['seq'],
            mode='markers',
            name='Anomalies',
            marker=dict(color='#e74c3c', size=16, symbol='diamond', line=dict(color='#c0392b', width=2)),
            text=anomalies['triggers'],
            hovertemplate='<b>🔴 ANOMALY</b><br>%{x}<br>Trigger: %{text}<extra></extra>'
        ))

    fig.update_layout(
        title='Anomaly Timeline - Blue Line + Markers (All Events) & Red Diamonds (Anomalies)',
        xaxis_title='Time',
        yaxis_title='Event Sequence',
        height=280,
        template='plotly_dark',
        margin=dict(l=50, r=50, t=50, b=50),
        plot_bgcolor='#111111',
        paper_bgcolor='#0e1117',
        hovermode='closest'
    )

    return fig

def plot_anomaly_distribution(df):
    anomalies = df[df['is_anomaly'] == 1].copy()
    if anomalies.empty:
        return None

    sensor_breakdown = {
        '💡 Light': int(anomalies['ldr_anomaly'].sum()) if 'ldr_anomaly' in anomalies.columns else 0,
        '💪 Force': int(anomalies['force_anomaly'].sum()) if 'force_anomaly' in anomalies.columns else 0,
        '💨 Gas': int(anomalies['gas_anomaly'].sum()) if 'gas_anomaly' in anomalies.columns else 0,
        '🌡️ Temperature': int(anomalies['temp_anomaly'].sum()) if 'temp_anomaly' in anomalies.columns else 0,
        '💧 Humidity': int(anomalies['humidity_anomaly'].sum()) if 'humidity_anomaly' in anomalies.columns else 0
    }

    sensor_breakdown = {k: v for k, v in sensor_breakdown.items() if v > 0}
    if not sensor_breakdown:
        return None

    fig = px.pie(
        values=list(sensor_breakdown.values()),
        names=list(sensor_breakdown.keys()),
        title='Anomalies by Sensor Type'
    )
    fig.update_layout(height=350, template='plotly_dark', paper_bgcolor='#0e1117', font=dict(color='white'))
    return fig

# ---------------- MAIN DASHBOARD ----------------

def main():
    st.markdown("# 🔬 Chemical Industry Anomaly Detection Dashboard")
    st.markdown("### Real-time Sensor Monitoring & Anomaly Detection")

    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        if os.path.exists(DB_PATH):
            st.success("✅ Database connected")
        else:
            st.error("❌ Database not found")
            return

        time_window = st.select_slider(
            "📊 Time Window",
            options=[15, 30, 60, 120, 240],
            value=60,
            format_func=lambda x: f"{x} min"
        )

        st.markdown("---")
        st.info(f"⚡ Real-time (every {REFRESH_INTERVAL}s)")

        if st.button("🔄 Refresh Now", use_container_width=True):
            st.rerun()

    conn = get_db_connection()
    if not conn:
        st.error("Cannot connect to database")
        return

    readings_df = get_recent_readings(conn, minutes=time_window)
    if readings_df.empty:
        st.warning("⏳ No data available yet.")
        st.info("Backend is initializing...")
        time.sleep(1)
        st.rerun()
        return

    # Recompute anomalies in-memory using the exact thresholds you specified
    readings_df = apply_thresholds(readings_df)

    # Recompute stats from the freshly computed flags (do not rely on DB is_anomaly)
    total = len(readings_df)
    anomaly_count = int(readings_df['is_anomaly'].sum())
    normal_count = total - anomaly_count
    anomaly_rate = (anomaly_count / total * 100) if total > 0 else 0

    # Per-sensor anomaly counts (counting only rows where is_anomaly==1 to match previous behavior)
    df_anom_only = readings_df[readings_df['is_anomaly'] == 1]
    sensor_anomalies = {
        'gas': int(df_anom_only['gas_anomaly'].sum()) if 'gas_anomaly' in df_anom_only.columns else 0,
        'temp': int(df_anom_only['temp_anomaly'].sum()) if 'temp_anomaly' in df_anom_only.columns else 0,
        'humidity': int(df_anom_only['humidity_anomaly'].sum()) if 'humidity_anomaly' in df_anom_only.columns else 0,
        'force': int(df_anom_only['force_anomaly'].sum()) if 'force_anomaly' in df_anom_only.columns else 0,
        'ldr': int(df_anom_only['ldr_anomaly'].sum()) if 'ldr_anomaly' in df_anom_only.columns else 0
    }

    # ---------- ALERT POPUP (if ANY anomaly present) ----------
    if anomaly_count > 0:
        # Build a short message: counts and recent triggers
        recent = df_anom_only.sort_values('timestamp', ascending=False).head(5).copy()
        recent['timestamp_str'] = recent['timestamp'].dt.strftime('%H:%M:%S')
        recent_lines = [f"{r['timestamp_str']} — {r['triggers']} (LDR:{r['ldr']}, Force:{r['force']}, Gas:{r['gas']}, Temp:{r['temperature']}, Hum:{r['humidity']})" for _, r in recent.iterrows()]
        triggers_summary = df_anom_only['triggers'].value_counts().to_dict()

        alert_text = (
            f"🔴 CRITICAL ALERT — {anomaly_count} anomaly(ies) detected in the last {time_window} minutes.\n\n"
            f"Top triggers: {triggers_summary}\n\n"
            f"Recent anomalies (latest 5):\n" + "\n".join(recent_lines)
        )

        # Try a popup-style toast first (newer versions of Streamlit), else show error box
        try:
            # st.toast exists in newer versions — keep in try/except for compatibility
            st.toast(alert_text)
        except Exception:
            st.error(alert_text)

    # SUMMARY METRICS
    st.markdown("## 📊 Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📈 Total Readings", total)
    with col2:
        st.metric("🟢 Normal", normal_count)
    with col3:
        st.metric("🔴 Anomalies", anomaly_count)
    with col4:
        st.metric("📊 Anomaly Rate", f"{anomaly_rate:.1f}%")

    st.markdown("---")
    st.markdown("## 🎯 Anomalies by Sensor")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("💨 Gas", sensor_anomalies['gas'])
    c2.metric("🌡️ Temperature", sensor_anomalies['temp'])
    c3.metric("💧 Humidity", sensor_anomalies['humidity'])
    c4.metric("💪 Force", sensor_anomalies['force'])
    c5.metric("💡 Light", sensor_anomalies['ldr'])

    st.markdown("---")
    st.markdown("## 📍 Anomaly Timeline")
    fig_timeline = plot_anomaly_timeline(readings_df)
    if fig_timeline:
        st.plotly_chart(fig_timeline, use_container_width=True)

    st.markdown("---")
    st.markdown("## 📈 Real-Time Sensor Readings")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["💨 Gas", "🌡️ Temperature", "💧 Humidity", "💪 Force", "💡 Light"])

    with tab1:
        fig = plot_sensor_with_anomalies(readings_df, "Gas (MQ2)", "gas")
        if fig: st.plotly_chart(fig, use_container_width=True)
    with tab2:
        fig = plot_sensor_with_anomalies(readings_df, "Temperature (°C)", "temperature")
        if fig: st.plotly_chart(fig, use_container_width=True)
    with tab3:
        fig = plot_sensor_with_anomalies(readings_df, "Humidity (%)", "humidity")
        if fig: st.plotly_chart(fig, use_container_width=True)
    with tab4:
        fig = plot_sensor_with_anomalies(readings_df, "Force (FSR)", "force")
        if fig: st.plotly_chart(fig, use_container_width=True)
    with tab5:
        fig = plot_sensor_with_anomalies(readings_df, "Light Intensity (LDR)", "ldr")
        if fig: st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("## 🔍 Anomaly Analysis")
    col_a, col_b = st.columns(2)
    with col_a:
        fig = plot_anomaly_distribution(readings_df)
        if fig: st.plotly_chart(fig, use_container_width=True)
    with col_b:
        st.info("📊 Sensor Breakdown\n\nAnomalies detected per sensor type")

    st.markdown("---")
    st.markdown("## 🚨 Active Anomalies")
    anomalies_df = readings_df[readings_df['is_anomaly'] == 1].sort_values('timestamp', ascending=False)
    if not anomalies_df.empty:
        st.info(f"🔴 **{len(anomalies_df)} Active Anomaly(ies) Detected**")
        display_df = anomalies_df[['timestamp', 'ldr', 'force', 'gas', 'temperature', 'humidity', 'triggers', 'anomaly_score']].copy()
        display_df['timestamp'] = display_df['timestamp'].dt.strftime('%H:%M:%S')
        if 'anomaly_score' in display_df.columns:
            display_df['anomaly_score'] = display_df['anomaly_score'].round(4)
        display_df = display_df.rename(columns={
            'timestamp': '⏰ Time', 'ldr': '💡 LDR', 'force': '💪 Force', 'gas': '💨 Gas',
            'temperature': '🌡️ Temp', 'humidity': '💧 Humidity', 'triggers': '⚠️ Trigger', 'anomaly_score': '📊 Score'
        })
        st.dataframe(display_df, use_container_width=True, height=400)
    else:
        st.success("✅ No Active Anomalies Detected!", icon="✅")

    st.markdown("---")
    st.markdown("## 📋 All Sensor Readings")
    show_count = st.select_slider("Show last N readings:", options=[10, 20, 50, 100], value=20)
    display_all_df = readings_df.tail(show_count)[['timestamp', 'ldr', 'force', 'gas', 'temperature', 'humidity', 'is_anomaly', 'triggers']].copy()
    display_all_df['timestamp'] = display_all_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    display_all_df['Status'] = display_all_df['is_anomaly'].apply(lambda x: '🔴 ANOMALY' if x == 1 else '🟢 NORMAL')
    st.dataframe(display_all_df[['timestamp', 'ldr', 'force', 'gas', 'temperature', 'humidity', 'Status', 'triggers']], use_container_width=True, height=500)

    conn.close()
    st.info(f"⏱️ Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Next refresh in {REFRESH_INTERVAL}s...")
    time.sleep(REFRESH_INTERVAL)
    st.rerun()

if __name__ == "__main__":
    main()
