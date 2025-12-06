from flask import Flask, request, jsonify, Response, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import base64
from face_engine import FaceEngine
from datetime import datetime, timedelta
import json
import os
import threading

app = Flask(__name__)
CORS(app)

# Initialize face recognition engine
face_engine = FaceEngine()

# Attendance tracking
ATTENDANCE_FILE = 'attendance_log.json'

# Cooldown tracking
last_attendance_time = {}
COOLDOWN_MINUTES = 30

# IP Camera configuration
camera = None
camera_lock = threading.Lock()
camera_url = None

# Path to frontend files
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend', 'public')

# ============== HTML FILE SERVING ROUTES ==============

@app.route('/')
def serve_index():
    """Serve the main index page"""
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/admin_dashboard.html')
def serve_admin_dashboard():
    """Serve the admin dashboard"""
    return send_from_directory(FRONTEND_DIR, 'admin_dashboard.html')

@app.route('/register.html')
def serve_register():
    """Serve the registration page"""
    return send_from_directory(FRONTEND_DIR, 'register.html')

@app.route('/<path:filename>')
def serve_static_files(filename):
    """Serve static files (CSS, JS, images, etc.)"""
    try:
        return send_from_directory(FRONTEND_DIR, filename)
    except:
        return jsonify({'error': 'File not found'}), 404

# ============== EXISTING API ROUTES ==============

def load_attendance():
    """Load attendance from file"""
    if os.path.exists(ATTENDANCE_FILE):
        try:
            with open(ATTENDANCE_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_attendance(data):
    """Save attendance to file"""
    try:
        with open(ATTENDANCE_FILE, 'w') as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving attendance: {e}")
        return False

def get_camera():
    """Get or create camera connection"""
    global camera, camera_url
    
    with camera_lock:
        if camera is None or not camera.isOpened():
            if camera_url:
                print(f"Connecting to IP camera: {camera_url}")
                
                # Try different backends for better compatibility
                if camera_url.startswith('rtsp://'):
                    camera = cv2.VideoCapture(camera_url, cv2.CAP_FFMPEG)
                else:
                    camera = cv2.VideoCapture(camera_url)
                
                # Set camera properties for better performance
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Give it time to connect
                import time
                time.sleep(1)
                
                if not camera.isOpened():
                    print("Failed to connect to IP camera")
                    camera = None
                    return None
                else:
                    print("Successfully connected to IP camera")
                    # Try to read a test frame
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        print("Camera opened but cannot read frames")
                        camera.release()
                        camera = None
                        return None
        
        return camera

def release_camera():
    """Release camera connection"""
    global camera
    
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
            print("Camera released")

@app.route('/camera/connect', methods=['POST'])
def connect_camera():
    """Connect to IP camera"""
    global camera_url
    
    try:
        data = request.get_json()
        
        if not data or 'url' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing camera URL'
            }), 400
        
        release_camera()
        camera_url = data['url']
        
        print(f"Attempting to connect to: {camera_url}")
        
        cam = None
        
        try:
            if camera_url.startswith('rtsp://'):
                cam = cv2.VideoCapture(camera_url, cv2.CAP_FFMPEG)
            else:
                cam = cv2.VideoCapture(camera_url)
            
            import time
            time.sleep(2)
            
            if cam.isOpened():
                for i in range(5):
                    ret, frame = cam.read()
                    if ret and frame is not None:
                        print(f"✓ Successfully connected! Frame size: {frame.shape}")
                        camera = cam
                        
                        return jsonify({
                            'success': True,
                            'message': 'Successfully connected to IP camera',
                            'resolution': f"{frame.shape[1]}x{frame.shape[0]}"
                        }), 200
                    time.sleep(0.5)
            
            cam.release()
        except Exception as e:
            print(f"OpenCV connection failed: {e}")
            if cam:
                cam.release()
        
        camera_url = None
        return jsonify({
            'success': False,
            'message': 'Failed to connect. Please check:\n1. URL is correct\n2. Phone and PC are on same network\n3. Try: http://YOUR_IP:8080/video or /shot.jpg'
        }), 400
        
    except Exception as e:
        print(f"Error connecting to camera: {e}")
        release_camera()
        camera_url = None
        return jsonify({
            'success': False,
            'message': f'Connection error: {str(e)}'
        }), 500

@app.route('/camera/disconnect', methods=['POST'])
def disconnect_camera():
    """Disconnect from IP camera"""
    global camera_url
    
    try:
        release_camera()
        camera_url = None
        
        return jsonify({
            'success': True,
            'message': 'Camera disconnected'
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        }), 500

@app.route('/camera/status', methods=['GET'])
def camera_status():
    """Get camera connection status"""
    global camera_url
    
    cam = get_camera()
    is_connected = cam is not None and cam.isOpened()
    
    return jsonify({
        'connected': is_connected,
        'url': camera_url if is_connected else None
    }), 200

@app.route('/camera/capture', methods=['GET'])
def capture_frame():
    """Capture a single frame from IP camera"""
    try:
        cam = get_camera()
        
        if cam is None or not cam.isOpened():
            return jsonify({
                'success': False,
                'message': 'Camera not connected'
            }), 400
        
        ret, frame = cam.read()
        
        if not ret or frame is None:
            return jsonify({
                'success': False,
                'message': 'Failed to capture frame'
            }), 400
        
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}'
        }), 200
        
    except Exception as e:
        print(f"Error capturing frame: {e}")
        return jsonify({
            'success': False,
            'message': f'Capture error: {str(e)}'
        }), 500

@app.route('/register', methods=['POST'])
def register_face():
    """Register a new face"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data or 'name' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing image or name in request'
            }), 400
        
        name = data['name'].strip()
        if not name:
            return jsonify({
                'success': False,
                'message': 'Name cannot be empty'
            }), 400
        
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'success': False,
                'message': 'Invalid image data'
            }), 400
        
        success, message = face_engine.register_face(image, name)
        
        if success:
            return jsonify({
                'success': True,
                'message': message,
                'total_faces': len(face_engine.known_face_names)
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': message
            }), 400
            
    except Exception as e:
        print(f"Error in /register: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/recognize', methods=['POST'])
def recognize_face():
    """Recognize faces in an image"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing image in request'
            }), 400
        
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'success': False,
                'message': 'Invalid image data'
            }), 400
        
        face_locations, face_names = face_engine.recognize_faces(image)
        
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(image, (left, top), (right, bottom), color, 2)
            cv2.rectangle(image, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(image, name, (left + 6, bottom - 6), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'faces': [{'name': name, 'location': loc} 
                     for name, loc in zip(face_names, face_locations)]
        }), 200
        
    except Exception as e:
        print(f"Error in /recognize: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/recognize-from-camera', methods=['POST'])
def recognize_from_camera():
    """Capture from IP camera and recognize faces"""
    try:
        global camera_url
        
        if not camera_url:
            return jsonify({
                'success': False,
                'message': 'Camera not connected'
            }), 400
        
        frame = None
        
        cam = get_camera()
        if cam and cam.isOpened():
            ret, frame = cam.read()
            if not ret or frame is None:
                print("Failed to read from video stream, trying snapshot...")
        
        if frame is None and camera_url:
            try:
                import urllib.request
                
                snapshot_urls = [
                    camera_url.replace('/video', '/shot.jpg'),
                    camera_url.replace('/videofeed', '/shot.jpg'),
                    camera_url + '/shot.jpg' if not camera_url.endswith('/') else camera_url + 'shot.jpg',
                    camera_url.replace(':8080/', ':8080/shot.jpg')
                ]
                
                for snap_url in snapshot_urls:
                    try:
                        print(f"Trying snapshot URL: {snap_url}")
                        with urllib.request.urlopen(snap_url, timeout=5) as response:
                            img_data = response.read()
                            nparr = np.frombuffer(img_data, np.uint8)
                            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            if frame is not None:
                                print(f"✓ Got frame from snapshot: {snap_url}")
                                break
                    except:
                        continue
            except Exception as e:
                print(f"Snapshot method failed: {e}")
        
        if frame is None:
            return jsonify({
                'success': False,
                'message': 'Failed to capture frame from camera'
            }), 400
        
        face_locations, face_names = face_engine.recognize_faces(frame)
        
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'faces': [{'name': name, 'location': loc} 
                     for name, loc in zip(face_names, face_locations)]
        }), 200
        
    except Exception as e:
        print(f"Error in /recognize-from-camera: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/log-attendance', methods=['POST'])
def log_attendance():
    """Log attendance for a person with cooldown check"""
    try:
        data = request.get_json()
        
        if not data or 'name' not in data:
            return jsonify({
                'success': False,
                'message': 'Missing name in request'
            }), 400
        
        name = data['name']
        location = data.get('location', 'Unknown')
        cooldown_minutes = data.get('cooldown', COOLDOWN_MINUTES)
        current_time = datetime.now()
        
        if name in last_attendance_time:
            time_since_last = current_time - last_attendance_time[name]
            cooldown_delta = timedelta(minutes=cooldown_minutes)
            
            if time_since_last < cooldown_delta:
                minutes_remaining = (cooldown_delta - time_since_last).total_seconds() / 60
                return jsonify({
                    'success': False,
                    'message': f'Cooldown active: {minutes_remaining:.1f} minutes remaining',
                    'in_cooldown': True,
                    'minutes_remaining': round(minutes_remaining, 1)
                }), 429
        
        last_attendance_time[name] = current_time
        timestamp = current_time.isoformat()
        
        attendance = load_attendance()
        today = current_time.strftime('%Y-%m-%d')
        
        if today not in attendance:
            attendance[today] = {}
        
        if name not in attendance[today]:
            attendance[today][name] = {
                'first_seen': timestamp,
                'last_seen': timestamp,
                'location': location,
                'count': 1
            }
            print(f"✓ NEW ATTENDANCE: {name} at {location}")
            is_new = True
        else:
            attendance[today][name]['last_seen'] = timestamp
            attendance[today][name]['count'] += 1
            print(f"Updated: {name} detected again at {location}")
            is_new = False
        
        if save_attendance(attendance):
            return jsonify({
                'success': True,
                'message': f'Attendance logged for {name}',
                'is_new': is_new,
                'in_cooldown': False
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': 'Failed to save attendance'
            }), 500
            
    except Exception as e:
        print(f"Error in /log-attendance: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/attendance', methods=['GET'])
def get_attendance():
    """Get attendance records"""
    try:
        date = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))
        
        attendance = load_attendance()
        
        if date in attendance:
            records = []
            for name, data in attendance[date].items():
                records.append({
                    'name': name,
                    'first_seen': data['first_seen'],
                    'last_seen': data['last_seen'],
                    'count': data['count']
                })
            
            return jsonify({
                'success': True,
                'date': date,
                'records': records,
                'total': len(records)
            }), 200
        else:
            return jsonify({
                'success': True,
                'date': date,
                'records': [],
                'total': 0
            }), 200
            
    except Exception as e:
        print(f"Error in /attendance: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/attendance/export', methods=['GET'])
def export_attendance():
    """Export attendance for a date range"""
    try:
        start_date = request.args.get('start', datetime.now().strftime('%Y-%m-%d'))
        end_date = request.args.get('end', datetime.now().strftime('%Y-%m-%d'))
        
        attendance = load_attendance()
        
        export_data = {}
        current = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        
        while current <= end:
            date_str = current.strftime('%Y-%m-%d')
            if date_str in attendance:
                export_data[date_str] = attendance[date_str]
            current += timedelta(days=1)
        
        return jsonify({
            'success': True,
            'data': export_data,
            'start_date': start_date,
            'end_date': end_date
        }), 200
        
    except Exception as e:
        print(f"Error in /attendance/export: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/faces', methods=['GET'])
def get_faces():
    """Get list of all registered faces"""
    try:
        faces = face_engine.get_registered_faces()
        return jsonify({
            'success': True,
            'faces': faces,
            'total': len(faces)
        }), 200
    except Exception as e:
        print(f"Error in /faces: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/delete/<name>', methods=['DELETE'])
def delete_face(name):
    """Delete a registered face"""
    try:
        success, message = face_engine.delete_face(name)
        
        if success:
            if name in last_attendance_time:
                del last_attendance_time[name]
            
            return jsonify({
                'success': True,
                'message': message,
                'total_faces': len(face_engine.known_face_names)
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': message
            }), 404
            
    except Exception as e:
        print(f"Error in /delete: {e}")
        return jsonify({
            'success': False,
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    cam = get_camera()
    
    return jsonify({
        'status': 'ok',
        'registered_faces': len(face_engine.known_face_names),
        'camera_connected': cam is not None and cam.isOpened(),
        'timestamp': datetime.now().isoformat()
    }), 200

if __name__ == '__main__':
    print("\n" + "="*70)
    print("  🎓 AUTOMATIC ATTENDANCE SYSTEM - Flask Backend with IP Camera")
    print("="*70)
    print(f"  📊 Registered faces: {len(face_engine.known_face_names)}")
    if face_engine.known_face_names:
        print(f"  👥 Names: {', '.join(face_engine.known_face_names)}")
    
    print("\n  🌐 Web Pages:")
    print("    http://localhost:5000/                    - Main page")
    print("    http://localhost:5000/admin_dashboard.html - Admin Dashboard")
    print("    http://localhost:5000/register.html        - Register Employee")
    
    print("\n  📡 API endpoints:")
    print("    POST   /camera/connect         - Connect to IP camera")
    print("    POST   /camera/disconnect      - Disconnect from IP camera")
    print("    GET    /camera/status          - Get camera status")
    print("    GET    /camera/capture         - Capture single frame")
    print("    POST   /recognize-from-camera  - Recognize from IP camera")
    print("    POST   /register               - Register a new face")
    print("    POST   /recognize              - Recognize faces")
    print("    POST   /log-attendance         - Log attendance (with cooldown)")
    print("    GET    /attendance             - Get attendance records")
    print("    GET    /attendance/export      - Export attendance data")
    print("    GET    /faces                  - List registered faces")
    print("    DELETE /delete/<name>          - Delete a face")
    print("    GET    /health                 - Health check")
    print("\n  🌐 Server starting on http://localhost:5000")
    print("="*70 + "\n")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    finally:
        release_camera()