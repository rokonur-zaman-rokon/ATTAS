import cv2
import serial
import threading
import time
import serial.tools.list_ports
import urllib.request  
from ultralytics import YOLO
from flask import Flask, jsonify, render_template, Response

app = Flask(__name__)

# --- CONFIGURATION ---
CAMERA_URL = "http://192.168.4.2:81/stream"

# ⚠️ MANUALLY OVERRIDE THIS IF AUTO-DETECT FAILS (e.g., "COM3", "COM4", "/dev/ttyUSB0")
MANUAL_COM_PORT = "COM11"  

# system_data stores the current state to be read by the Web Dashboard
system_data = {"distance": 0, "target": "NOT DETECTED", "servo_x": 90, "servo_y": 90, "laser": "OFF"}

# Shared variables for the video stream
output_frame = None
lock = threading.Lock()

# Pan/Tilt constraints (Moderate Range: 60 to 120 degrees)
pan, tilt = 90.0, 90.0 
PAN_MIN, PAN_MAX = 60, 120
TILT_MIN, TILT_MAX = 75, 105

# --- HARDWARE CONNECTION ---
def find_esp32():
    """Automatically finds the COM port for the ESP32."""
    if MANUAL_COM_PORT:
        print(f"[*] Attempting manual connection to forced port: {MANUAL_COM_PORT}")
        try:
            return serial.Serial(MANUAL_COM_PORT, 115200, timeout=0.01)
        except Exception as e:
            print(f"[-] Manual port connection failed: {e}")
            return None

    print("[*] Scanning available system COM ports...")
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[!] No physical COM ports found. Check your USB cable link!")
        return None

    for p in ports:
        print(f"[ Found Port ] Device: {p.device} | Description: {p.description}")
        if any(x in p.description for x in ["CP210", "CH340", "USB Serial", "Arduino"]):
            try:
                connection = serial.Serial(p.device, 115200, timeout=0.01)
                print(f"[+] SUCCESS: Auto-connected to Dev Kit on {p.device}")
                return connection
            except Exception as e:
                print(f"[-] Port found ({p.device}), but could not open: {e}")
    return None

ser = find_esp32()
if not ser:
    print("[⚠️ WARNING] Dev Kit NOT connected. Tracking will run, but no hardware commands will send.")

model = YOLO("yolov8n.pt") 

def serial_reader():
    """Background thread to listen for distance data from ESP32."""
    global system_data
    while True:
        if ser and ser.in_waiting > 0:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if line.startswith("D:"):
                    d_val = line.split(":")[1]
                    system_data["distance"] = d_val if float(d_val) > 0 else "---"
            except: pass
        time.sleep(0.05)

def tracking_loop():
    """Main AI Brain: Processes video, finds people, and moves servos."""
    global pan, tilt, output_frame, system_data
    
    print(f"[*] Connecting to camera stream backend: {CAMERA_URL}")
    cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_URL)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Camera link dropped. Reconnecting...")
            cap.release()
            time.sleep(2)
            cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue

        frame = cv2.resize(frame, (320, 240))
        results = model.track(frame, persist=True, verbose=False)
        
        detected = False
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                if int(box.cls[0]) == 0: 
                    detected = True
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    tx, ty = (x1 + x2) / 2, (y1 + y2) / 2 
                    
                    err_x = tx - 160  
                    err_y = ty - 120  
                    
                    if abs(err_x) > 10: pan -= err_x * 0.05 
                    if abs(err_y) > 10: tilt += err_y * 0.05

                    pan = max(PAN_MIN, min(PAN_MAX, pan))
                    tilt = max(TILT_MIN, min(TILT_MAX, tilt))

                    # Send command: "Pan,Tilt,LaserState\n"
                    if ser:
                        cmd = f"{int(pan)},{int(tilt)},1\n"
                        ser.write(cmd.encode())
                        print(f"[➔ TX] Target detected! Sending: {cmd.strip()}")
                    else:
                        print(f"[⚠️ BLOCKED] AI tracking active, but Dev Kit serial is disconnected.")

                    system_data.update({
                        "target": "DETECTED", 
                        "servo_x": int(pan), 
                        "servo_y": int(tilt), 
                        "laser": "ON"
                    })
                    break
        
        if not detected:
            if ser: 
                cmd = f"{int(pan)},{int(tilt)},0\n"
                ser.write(cmd.encode())
            system_data.update({"target": "NOT DETECTED", "laser": "OFF"})

        with lock:
            output_frame = results[0].plot().copy()

# --- WEB SERVER ROUTES ---
@app.route('/')
def home(): return render_template("index.html")

@app.route('/data')
def data(): return jsonify(system_data)

@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            with lock:
                if output_frame is None: 
                    time.sleep(0.03)
                    continue
                _, buffer = cv2.imencode(".jpg", output_frame)
            yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(buffer) + b'\r\n')
            time.sleep(0.03)
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    threading.Thread(target=serial_reader, daemon=True).start()
    threading.Thread(target=tracking_loop, daemon=True).start()
    app.run(host='0.0.0.0', port=5000)