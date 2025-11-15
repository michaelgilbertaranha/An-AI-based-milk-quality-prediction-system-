import streamlit as st
import joblib
import pandas as pd
import paho.mqtt.client as mqtt
import json
import queue
import time
from datetime import datetime, timedelta

# --- 1. Load BOTH Models ---
if 'classifier_model' not in st.session_state:
    try:
        st.session_state.classifier_model = joblib.load('milk_model.joblib')
    except FileNotFoundError:
        st.error("Error: 'milk_model.joblib' not found. Please run train_model.py.")
        st.stop()

if 'timer_model' not in st.session_state:
    try:
        st.session_state.timer_model = joblib.load('milk_timer_model.joblib')
    except FileNotFoundError:
        st.error("Error: 'milk_timer_model.joblib' not found. Please run train_timer_model.py.")
        st.stop()

# --- 2. Initialize Queue in Session State ---
if 'data_queue' not in st.session_state:
    st.session_state.data_queue = queue.Queue()

# --- 3. Create the Web App Interface ---
st.title("🥛 Live Milk Quality & Spoilage Dashboard 🤖")
st.write("Listening for live sensor data...")

st.header("Live Sensor Readings")
col1, col2, col3 = st.columns(3)
with col1:
    ph_placeholder = st.metric(label="pH Value", value="--")
with col2:
    temp_placeholder = st.metric(label="Temperature (°C)", value="--")
with col3:
    odor_placeholder = st.metric(label="Odor (0 or 1)", value="--")

st.header("AI Predictions")
pred_col1, pred_col2 = st.columns(2)
with pred_col1:
    quality_placeholder = st.empty()
with pred_col2:
    countdown_placeholder = st.empty()

# --- 4. MQTT Connection Settings ---
MQTT_BROKER = "broker.hivemq.com"
MQTT_TOPIC = "milk/sensors"

if 'mqtt_client' not in st.session_state:
    st.session_state.mqtt_client = None

# --- 5. Define MQTT Callback Functions ---
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT Broker!")
        client.subscribe(MQTT_TOPIC)
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    data_queue = userdata
    try:
        data = json.loads(msg.payload.decode())
        data_queue.put(data)
    except json.JSONDecodeError:
        print("Error decoding JSON payload")

# --- 6. Set up and Start the MQTT Client (Only Once) ---
if st.session_state.mqtt_client is None:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
    client.user_data_set(st.session_state.data_queue)
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(MQTT_BROKER, 1883, 60)
        client.loop_start()
        st.session_state.mqtt_client = client
    except Exception as e:
        st.error(f"Could not connect to MQTT Broker. Error: {e}")
        st.stop()

# Ensure we have a place to store an active countdown end time
if 'countdown_end' not in st.session_state:
    st.session_state.countdown_end = None

# --- 7. Main App Loop ---
# Use a non-blocking pattern so we can update countdown every second
while True:
    try:
        # Try to get new data (short timeout so loop can update countdown)
        data = st.session_state.data_queue.get(timeout=0.5)
        # Format data for models
        new_sample_df = pd.DataFrame([data])
        features = ['pH', 'Temprature', 'Odor']  # keep same keys as incoming JSON
        new_sample_df = new_sample_df[features]

        # Model predictions
        predicted_grade = st.session_state.classifier_model.predict(new_sample_df)[0]
        hours_left_model = st.session_state.timer_model.predict(new_sample_df)[0]

        # If pH < 5.0, FORCE hours_left to 2 hours (as requested)
        if data.get('pH', 999) < 6.0:
            hours_left = 2
            # set a countdown end timestamp (now + 2 hours)
            st.session_state.countdown_end = datetime.now() + timedelta(hours=hours_left)
        else:
            # no forced override: use model's hours_left and clear any previous forced countdown
            hours_left = float(hours_left_model)
            # If there was an existing countdown from earlier critical event we may keep it
            # but for simplicity, clear it when data is safe (you can change this behavior)
            st.session_state.countdown_end = None

        # Update always-visible sensor metrics
        try:
            ph_placeholder.metric(label="pH Value", value=f"{data['pH']:.2f}")
        except Exception:
            ph_placeholder.metric(label="pH Value", value=str(data.get('pH', "--")))

        try:
            temp_placeholder.metric(label="Temperature (°C)", value=f"{data['Temprature']:.1f}")
        except Exception:
            temp_placeholder.metric(label="Temperature (°C)", value=str(data.get('Temprature', "--")))

        odor_placeholder.metric(label="Odor (0 or 1)", value=data.get('Odor', "--"))

        # Conditional display
        if data.get('pH', 999) < 5.0:
            # Danger zone: show countdown (we already set countdown_end)
            quality_placeholder.empty()
            # immediate display of the computed countdown
            remaining = st.session_state.countdown_end - datetime.now()
            if remaining.total_seconds() <= 0:
                countdown_placeholder.metric(
                    label="⚠️ TIME CRITICAL ⚠️",
                    value="0h 0m 0s",
                    delta="Spoilage time reached",
                    delta_color="inverse"
                )
                # countdown finished; clear it
                st.session_state.countdown_end = None
            else:
                total_seconds = int(remaining.total_seconds())
                hrs = total_seconds // 3600
                mins = (total_seconds % 3600) // 60
                secs = total_seconds % 60
                time_display = f"{hrs}h {mins}m {secs}s"
                countdown_placeholder.metric(
                    label="⚠️ TIME CRITICAL ⚠️",
                    value=time_display,
                
                    delta_color="inverse"
                )

        else:
            # Safe zone: show quality status and clear countdown visual
            countdown_placeholder.empty()
            if predicted_grade == 'high':
                quality_placeholder.success("Quality: HIGH ✅")
            elif predicted_grade == 'medium':
                quality_placeholder.warning("Quality: MEDIUM ⚠️")
            else:
                quality_placeholder.error("Quality: LOW ❌")

    except queue.Empty:
        # No new data arrived in this short window — update running countdown (if any)
        if st.session_state.countdown_end is not None:
            remaining = st.session_state.countdown_end - datetime.now()
            if remaining.total_seconds() <= 0:
                # countdown finished
                countdown_placeholder.metric(
                    label="⚠️ TIME CRITICAL ⚠️",
                    value="0h 0m 0s",
                    delta="Spoilage time reached",
                    delta_color="inverse"
                )
                st.session_state.countdown_end = None
            else:
                total_seconds = int(remaining.total_seconds())
                hrs = total_seconds // 3600
                mins = (total_seconds % 3600) // 60
                secs = total_seconds % 60
                time_display = f"{hrs}h {mins}m {secs}s"
                # only update countdown area so other parts stay responsive
                countdown_placeholder.metric(
                    label="⚠️ TIME CRITICAL ⚠️",
                    value=time_display,
                   
                    delta_color="inverse"
                )

        # small sleep to avoid busy-looping — also controls update frequency of the countdown
        time.sleep(1)
        continue

    except Exception as e:
        print(f"Error processing data or updating UI: {e}")
        # keep loop alive despite errors
        time.sleep(0.5)
        continue
