#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BACKEND SERVICE - RASPBERRY PI 3 B+ DEPLOYMENT (FINAL v4.1)
Isolation Forest + Rule-Based Anomaly Detection for Chemical Industry Sensors

CHANGES IN v4.1 (per your request):
✓ Model anomaly threshold set to 0.40 (NOT 0.05 / NOT 0.50)
✓ LDR Normal: 235–245  → Anomaly: <235
✓ Force Normal: 233–235 → Anomaly: <233 or >235
✓ Gas Normal: 40–70     → Anomaly: >=80
✓ Temp Normal: 22–32 °C → Anomaly: <18 or >33 °C
✓ Humidity Normal: 50–85% → Anomaly: <35 or >=90%
"""

import sqlite3
import time
import numpy as np
import joblib
from datetime import datetime
import sys
import signal
import smbus2
import board
import adafruit_dht

# --------------------- CONFIG ---------------------

MODEL_PATH = 'isolation_forest_improved_v3.4_production.pkl'  
DB_PATH = 'sensor_data.db'
SAMPLE_INTERVAL = 2.0  # seconds

# Use 0.40 threshold (per spec)
PRODUCTION_THRESHOLD = 0.40

# Minimum confidence for printing extra details (console) / alerting
# Lowered to 0.50 for more sensitivity in real-time detection.
MIN_CONFIDENCE_FOR_ALERT = 0.50

# PCF8591 (LDR/FSR/MQ2) config
I2C_ADDRESS = 0x48
CONTROL_BYTE = 0x40

# Sensor ranges for rule-based checks (as provided)
SENSOR_RANGES = {
    'LDR':          {'normal': (235, 245), 'anomaly': '<235'},
    'Force':        {'normal': (233, 235), 'anomaly': '<233 or >235'},
    'Gas':          {'normal': (40, 70),   'anomaly': '>=80'},
    'Temperature':  {'normal': (22, 32),   'anomaly': '<18 or >33'},
    'Humidity':     {'normal': (50, 85),   'anomaly': '<35 or >=90'}
}

# ----------------- HARDWARE INIT ------------------

bus = smbus2.SMBus(1)
dht_device = adafruit_dht.DHT11(board.D26)

print("=" * 90)
print("✓ BACKEND INITIALIZED WITH THRESHOLD 0.40 (v4.1)")
print("=" * 90)
print("\nSensor Normal Ranges (Anomaly rules in parentheses):")
for sensor, ranges in SENSOR_RANGES.items():
    print(f"  {sensor:12s}: {ranges['normal']} (Anomaly: {ranges['anomaly']})")
print(f"\nModel Threshold:         {PRODUCTION_THRESHOLD}")
print(f"Min Confidence (alerts): {MIN_CONFIDENCE_FOR_ALERT*100:.0f}%")
print("=" * 90)

# ---------------- SENSOR READING ------------------

def read_analog(channel: int) -> int:
    """Read from PCF8591 analog channel (0–3) and return 0–255."""
    if not (0 <= channel <= 3):
        raise ValueError("Channel must be 0–3")
    control = CONTROL_BYTE + channel
    bus.write_byte(I2C_ADDRESS, control)
    _ = bus.read_byte(I2C_ADDRESS)  # throw-away
    return bus.read_byte(I2C_ADDRESS)

def create_engineered_features(ldr, force, gas, temperature, humidity):
    """Feature engineering for model."""
    engineered = {}
    engineered['LDR_Force_Ratio'] = ldr / (force + 1e-6)
    engineered['Gas_Temp_Interaction'] = gas * temperature
    engineered['Humidity_Temp_Diff'] = abs(humidity - temperature)
    arr = np.array([ldr, force, gas, temperature, humidity], dtype=float)
    engineered['Sensor_Variance'] = np.std(arr)
    engineered['Sensor_Range'] = float(np.max(arr) - np.min(arr))
    return engineered

def read_all_sensors():
    """Read all sensors and return raw values dict or None on failure."""
    try:
        ldr_raw = read_analog(0)
        fsr_raw = read_analog(1)
        mq2_raw = read_analog(2)

        temp_c = None
        hum = None
        for attempt in range(3):
            try:
                temp_c = dht_device.temperature
                hum = dht_device.humidity
                if temp_c is not None and hum is not None:
                    break
            except RuntimeError:
                if attempt < 2:
                    time.sleep(0.5)

        if temp_c is None or hum is None:
            return None

        return {
            'ldr': int(ldr_raw),
            'force': int(fsr_raw),
            'gas': int(mq2_raw),
            'temperature': float(temp_c),
            'humidity': float(hum),
        }
    except Exception as e:
        print(f"❌ Sensor read error: {e}")
        return None

# ----------------- DATABASE LAYER -----------------

def init_database():
    """Initialize SQLite tables if not present."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            ldr INTEGER,
            force INTEGER,
            gas INTEGER,
            temperature REAL,
            humidity REAL,
            is_anomaly INTEGER,
            anomaly_score REAL,
            confidence REAL,
            severity TEXT,
            triggers TEXT,
            threshold_used REAL,
            ldr_anomaly INTEGER DEFAULT 0,
            force_anomaly INTEGER DEFAULT 0,
            gas_anomaly INTEGER DEFAULT 0,
            temp_anomaly INTEGER DEFAULT 0,
            humidity_anomaly INTEGER DEFAULT 0
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            severity TEXT,
            sensors_affected TEXT,
            message TEXT,
            acknowledged INTEGER DEFAULT 0
        )
    """)

    conn.commit()
    return conn

def insert_reading(conn, sensor_data, prediction, sensor_anomalies):
    """Insert one reading and (if any) an alert."""
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO sensor_readings
        (ldr, force, gas, temperature, humidity, is_anomaly,
         anomaly_score, confidence, severity, triggers, threshold_used,
         ldr_anomaly, force_anomaly, gas_anomaly, temp_anomaly, humidity_anomaly)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        sensor_data['ldr'],
        sensor_data['force'],
        sensor_data['gas'],
        sensor_data['temperature'],
        sensor_data['humidity'],
        1 if prediction['is_anomaly'] else 0,
        prediction['anomaly_score'],
        prediction['confidence'],
        prediction['severity'],
        prediction['triggers'],
        PRODUCTION_THRESHOLD,
        sensor_anomalies['ldr'],
        sensor_anomalies['force'],
        sensor_anomalies['gas'],
        sensor_anomalies['temperature'],
        sensor_anomalies['humidity'],
    ))

    if prediction['is_anomaly']:
        cursor.execute("""
            INSERT INTO alerts (severity, sensors_affected, message)
            VALUES (?, ?, ?)
        """, (
            prediction['severity'],
            prediction['triggers'],
            f"Anomaly: {prediction['triggers']} (Score: {prediction['anomaly_score']:.4f})"
        ))

    conn.commit()

# ----------------- MODEL LOADING ------------------

def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"❌ ERROR: Model not found: {MODEL_PATH}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ ERROR loading model: {e}")
        sys.exit(1)

# -------------- ANOMALY DETECTION ----------------

def detect_anomaly(sensor_data, model_package):
    """
    Detect anomaly via:
    1) Isolation Forest score (threshold = 0.40)
    2) Rule-based triggers (hard ranges above)
    """
    model = model_package['model']
    scaler = model_package['scaler']

    # Engineered features
    eng = create_engineered_features(
        sensor_data['ldr'],
        sensor_data['force'],
        sensor_data['gas'],
        sensor_data['temperature'],
        sensor_data['humidity']
    )

    X = np.array([[
        sensor_data['ldr'],
        sensor_data['force'],
        sensor_data['gas'],
        sensor_data['temperature'],
        sensor_data['humidity'],
        eng['LDR_Force_Ratio'],
        eng['Gas_Temp_Interaction'],
        eng['Humidity_Temp_Diff'],
        eng['Sensor_Variance'],
        eng['Sensor_Range'],
    ]], dtype=float)

    Xs = scaler.transform(X)
    anomaly_score = -model.score_samples(Xs)[0]  # higher => more anomalous

    # Apply threshold 0.40
    model_anomaly = anomaly_score >= PRODUCTION_THRESHOLD

    # Confidence (0–1)
    if model_anomaly:
        confidence = min((anomaly_score - PRODUCTION_THRESHOLD) /
                         max(1e-9, (1.0 - PRODUCTION_THRESHOLD)), 1.0)
    else:
        confidence = max(0.0, (PRODUCTION_THRESHOLD - anomaly_score) / PRODUCTION_THRESHOLD)

    # -------- Rule-based triggers (exact limits) --------
    triggers = []
    sensor_anomalies = {'ldr': 0, 'force': 0, 'gas': 0, 'temperature': 0, 'humidity': 0}

    if sensor_data['ldr'] < 235:
        triggers.append("⚠️ Light (LDR<235)")
        sensor_anomalies['ldr'] = 1

    if (sensor_data['force'] < 233) or (sensor_data['force'] > 235):
        triggers.append("⚠️ Pressure (Force out of 233–235)")
        sensor_anomalies['force'] = 1

    if sensor_data['gas'] >= 80:
        triggers.append("🔥 Gas (MQ2≥80)")
        sensor_anomalies['gas'] = 1

    # **Updated threshold: >33 instead of >34**
    if (sensor_data['temperature'] < 18) or (sensor_data['temperature'] > 33):
        triggers.append("⚠️ Temperature (<18 or >33 °C)")
        sensor_anomalies['temperature'] = 1

    if (sensor_data['humidity'] < 35) or (sensor_data['humidity'] >= 90):
        triggers.append("⚠️ Humidity (<35% or ≥90%)")
        sensor_anomalies['humidity'] = 1

    # Final decision: anomaly if model anomaly with confidence or any rule trigger
    rule_based_anomaly = len(triggers) > 0
    is_anomaly = (model_anomaly and confidence >= 0.5) or rule_based_anomaly

    # Severity determination
    if is_anomaly:
        if sensor_anomalies['gas'] == 1:
            severity = "❌ CRITICAL"
        elif rule_based_anomaly:
            severity = "⚠️ WARNING"
        elif confidence > 0.8:
            severity = "⚠️ MEDIUM"
        else:
            severity = "⚠️ LOW"
    else:
        severity = "✅ NORMAL"

    result = {
        'is_anomaly': is_anomaly,
        'anomaly_score': float(anomaly_score),
        'confidence': float(confidence),
        'severity': severity,
        'triggers': ', '.join(triggers) if triggers else 'None',
        'model_decision': model_anomaly,
        'rule_decision': rule_based_anomaly,
    }
    return result, sensor_anomalies

# ----------------- MAIN LOOP ---------------------

count = 0
anomaly_count = 0
conn = None

def signal_handler(sig, frame):
    """Graceful shutdown & summary."""
    print("\n\n🚩 Shutting down...")
    print("\n📜 Session Summary:")
    print(f"  Total readings: {count}")
    if count > 0:
        print(f"  Normal:    {count - anomaly_count} ({(count-anomaly_count)/count*100:.1f}%)")
        print(f"  Anomalies: {anomaly_count} ({anomaly_count/count*100:.1f}%)")
    print(f"  Database: {DB_PATH}")
    print(f"  Threshold: {PRODUCTION_THRESHOLD}")
    try:
        bus.close()
        dht_device.exit()
        if conn:
            conn.close()
    except:
        pass
    print("✅ Cleanup complete.\n")
    sys.exit(0)

def main():
    global count, anomaly_count, conn

    print("=" * 90)
    print("CHEMICAL INDUSTRY ANOMALY DETECTION - v4.1")
    print("Threshold 0.40 | Rule-based limits aligned with field specs")
    print("=" * 90)

    print("\nℹ️ Initializing...")
    conn = init_database()
    model_package = load_model()
    print("✅ Database initialized")
    print(f"✅ Model loaded: {MODEL_PATH}")

    print("\nSensor Ranges (Normal):")
    for s, r in SENSOR_RANGES.items():
        print(f"  {s:12s}: {r['normal']} (Anomaly: {r['anomaly']})")

    print(f"\n⚙️ Monitoring every {SAMPLE_INTERVAL}s …  (Ctrl+C to stop)")
    print("=" * 90)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        while True:
            data = read_all_sensors()
            if data is None:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ Sensor read failed")
                time.sleep(SAMPLE_INTERVAL)
                continue

            prediction, sensor_flags = detect_anomaly(data, model_package)
            insert_reading(conn, data, prediction, sensor_flags)

            count += 1
            if prediction['is_anomaly']:
                anomaly_count += 1

            status = "❌ ANOMALY" if prediction['is_anomaly'] else "✅ NORMAL"
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {status} | "
                  f"LDR:{data['ldr']:3d}  "
                  f"Force:{data['force']:3d}  "
                  f"Gas:{data['gas']:3d}  "
                  f"T:{data['temperature']:5.1f}°C  "
                  f"H:{data['humidity']:5.1f}% | "
                  f"Score:{prediction['anomaly_score']:.3f}  "
                  f"({count} total)")

            if prediction['is_anomaly']:
                if prediction['triggers'] != 'None':
                    print(f"      └── {prediction['severity']}: {prediction['triggers']}")
                elif prediction['confidence'] >= MIN_CONFIDENCE_FOR_ALERT:
                    print(f"      └── {prediction['severity']} (Model-based, Conf:{prediction['confidence']:.0%})")

            time.sleep(SAMPLE_INTERVAL)

    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        signal_handler(None, None)

if __name__ == "__main__":
    main()
