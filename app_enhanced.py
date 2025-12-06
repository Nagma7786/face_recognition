from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import base64
from face_engine import FaceEngine
from datetime import datetime, timedelta, date
import os
import threading
from database import db, Employee, Attendance, Camera, SystemLog

app = Flask(__name__)
CORS(app)

# ====== DATABASE CONFIG ======
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:root@127.0.0.1:3306/attendance_system'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ECHO'] = True
app.config['SQLALCHEMY_POOL_SIZE'] = 10
app.config['SQLALCHEMY_POOL_RECYCLE'] = 3600

db.init_app(app)

with app.app_context():
    db.create_all()
    print("✓ Database connected & tables created (auto)")

face_engine = FaceEngine()
last_attendance_time = {}
COOLDOWN_MINUTES = 30

camera = None
camera_lock = threading.Lock()
camera_url = None
active_camera_id = None

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend', 'public')


# ====== UTILITY FUNCTIONS ======
def create_tables():
    with app.app_context():
        try:
            db.create_all()
            print("✓ Database tables created successfully")
        except Exception as e:
            print(f"✗ Database connection failed: {e}")


def add_system_log(log_type, action, details, user='system'):
    try:
        log = SystemLog(log_type=log_type, action=action, details=details, user=user)
        db.session.add(log)
        db.session.commit()
    except Exception as e:
        print(f"Error adding log: {e}")
        db.session.rollback()


def get_camera():
    global camera, camera_url
    with camera_lock:
        if camera is None or not camera.isOpened():
            if camera_url:
                print(f"Connecting to IP camera: {camera_url}")
                if camera_url.startswith('rtsp://'):
                    camera = cv2.VideoCapture(camera_url, cv2.CAP_FFMPEG)
                else:
                    camera = cv2.VideoCapture(camera_url)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                import time
                time.sleep(1)
                if not camera.isOpened():
                    print("Failed to connect to IP camera")
                    camera = None
                    return None
        return camera


def release_camera():
    global camera
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
            print("Camera released")


# ====== FRONTEND ROUTES ======
@app.route('/')
def serve_index():
    return send_from_directory(FRONTEND_DIR, 'index.html')


@app.route('/admin_dashboard.html')
def serve_admin_dashboard():
    return send_from_directory(FRONTEND_DIR, 'admin_dashboard.html')


@app.route('/register.html')
def serve_register():
    return send_from_directory(FRONTEND_DIR, 'register.html')


@app.route('/<path:filename>')
def serve_static_files(filename):
    try:
        return send_from_directory(FRONTEND_DIR, filename)
    except:
        return jsonify({'error': 'File not found'}), 404


# ====== EMPLOYEE API ======
@app.route('/api/employees', methods=['GET'])
def get_employees():
    try:
        employees = Employee.query.filter_by(is_active=True).all()
        return jsonify({'success': True, 'employees': [e.to_dict() for e in employees], 'total': len(employees)}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/employees/<int:employee_id>', methods=['GET'])
def get_employee(employee_id):
    try:
        employee = Employee.query.get(employee_id)
        if employee:
            return jsonify({'success': True, 'employee': employee.to_dict()}), 200
        return jsonify({'success': False, 'message': 'Employee not found'}), 404
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/employees/add', methods=['POST'])
@app.route('/register-face', methods=['POST'])  # Alias to unify registration
def register_employee():
    """Add new employee with face registration"""
    try:
        data = request.get_json()
        if not data.get('name') or not data.get('image'):
            return jsonify({'success': False, 'message': 'Name and image are required'}), 400

        name = data['name'].strip()
        if Employee.query.filter_by(name=name).first():
            return jsonify({'success': False, 'message': f'Employee "{name}" already exists'}), 400

        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({'success': False, 'message': 'Invalid image data'}), 400

        success, message = face_engine.register_face(image, name)
        if not success:
            return jsonify({'success': False, 'message': message}), 400

        employee = Employee(
            name=name,
            email=data.get('email'),
            phone=data.get('phone'),
            department=data.get('department'),
            position=data.get('position')
        )
        db.session.add(employee)
        db.session.commit()
        add_system_log('registration', 'Employee Added', f'{name} registered', 'admin')

        return jsonify({'success': True, 'message': f'Employee {name} registered successfully', 'employee': employee.to_dict()}), 200

    except Exception as e:
        db.session.rollback()
        print(f"Error adding employee: {e}")
        return jsonify({'success': False, 'message': f'Server error: {str(e)}'}), 500


@app.route('/api/employees/<int:employee_id>', methods=['PUT'])
def update_employee(employee_id):
    try:
        employee = Employee.query.get(employee_id)
        if not employee:
            return jsonify({'success': False, 'message': 'Employee not found'}), 404
        data = request.get_json()
        for field in ['email', 'phone', 'department', 'position']:
            if field in data:
                setattr(employee, field, data[field])
        db.session.commit()
        add_system_log('employee', 'Employee Updated', f'{employee.name} updated', 'admin')
        return jsonify({'success': True, 'message': 'Employee updated successfully', 'employee': employee.to_dict()}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/employees/<int:employee_id>', methods=['DELETE'])
def delete_employee(employee_id):
    try:
        employee = Employee.query.get(employee_id)
        if not employee:
            return jsonify({'success': False, 'message': 'Employee not found'}), 404
        employee.is_active = False
        face_engine.delete_face(employee.name)
        db.session.commit()
        add_system_log('employee', 'Employee Deleted', f'{employee.name} removed', 'admin')
        return jsonify({'success': True, 'message': f'Employee {employee.name} deleted successfully'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


# ====== CAMERA API ======
@app.route('/api/cameras', methods=['GET'])
def get_cameras():
    try:
        cameras = Camera.query.filter_by(is_active=True).all()
        return jsonify({'success': True, 'cameras': [c.to_dict() for c in cameras], 'total': len(cameras)}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/cameras/add', methods=['POST'])
def add_camera():
    try:
        data = request.get_json()
        if not data.get('name') or not data.get('url'):
            return jsonify({'success': False, 'message': 'Name and URL are required'}), 400
        camera = Camera(
            name=data['name'], url=data['url'],
            location=data.get('location'), camera_type=data.get('camera_type', 'ip_camera')
        )
        db.session.add(camera)
        db.session.commit()
        add_system_log('camera', 'Camera Added', f'{data["name"]} at {data["url"]}', 'admin')
        return jsonify({'success': True, 'message': 'Camera added successfully', 'camera': camera.to_dict()}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/cameras/<int:camera_id>', methods=['DELETE'])
def delete_camera(camera_id):
    try:
        camera = Camera.query.get(camera_id)
        if not camera:
            return jsonify({'success': False, 'message': 'Camera not found'}), 404
        camera.is_active = False
        db.session.commit()
        add_system_log('camera', 'Camera Deleted', f'{camera.name} removed', 'admin')
        return jsonify({'success': True, 'message': 'Camera deleted successfully'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/cameras/<int:camera_id>/connect', methods=['POST'])
def connect_to_camera(camera_id):
    global camera_url, active_camera_id
    try:
        cam = Camera.query.get(camera_id)
        if not cam:
            return jsonify({'success': False, 'message': 'Camera not found'}), 404
        release_camera()
        camera_url = cam.url
        active_camera_id = camera_id
        cam.last_connected = datetime.utcnow()
        db.session.commit()
        add_system_log('camera', 'Camera Connected', cam.name, 'system')
        return jsonify({'success': True, 'message': f'Connected to {cam.name}', 'camera': cam.to_dict()}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ====== ATTENDANCE API ======
@app.route('/api/attendance/log', methods=['POST'])
def log_attendance_new():
    try:
        data = request.get_json()
        if not data.get('name'):
            return jsonify({'success': False, 'message': 'Name required'}), 400
        name = data['name']
        employee = Employee.query.filter_by(name=name, is_active=True).first()
        if not employee:
            return jsonify({'success': False, 'message': f'Employee {name} not found'}), 404

        cooldown_minutes = data.get('cooldown', COOLDOWN_MINUTES)
        current_time = datetime.now()
        if name in last_attendance_time:
            time_since_last = current_time - last_attendance_time[name]
            if time_since_last < timedelta(minutes=cooldown_minutes):
                minutes_remaining = (timedelta(minutes=cooldown_minutes) - time_since_last).total_seconds() / 60
                return jsonify({'success': False, 'message': f'Cooldown active ({minutes_remaining:.1f} min)', 'in_cooldown': True}), 429

        last_attendance_time[name] = current_time
        today = current_time.date()
        attendance = Attendance.query.filter_by(employee_id=employee.id, date=today).first()
        is_new = False
        if attendance:
            attendance.last_seen = current_time
            attendance.detection_count += 1
        else:
            attendance = Attendance(employee_id=employee.id, date=today, first_seen=current_time, last_seen=current_time, location=data.get('location', 'Unknown'), detection_count=1)
            db.session.add(attendance)
            is_new = True
        db.session.commit()
        add_system_log('attendance', 'Attendance Logged', name, 'system')
        return jsonify({'success': True, 'message': f'Attendance logged for {name}', 'is_new': is_new, 'attendance': attendance.to_dict()}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'success': False, 'message': str(e)}), 500


# ====== HEALTH CHECK ======
@app.route('/health', methods=['GET'])
def health():
    cam = get_camera()
    return jsonify({'status': 'ok', 'registered_faces': len(face_engine.known_face_names), 'camera_connected': cam is not None and cam.isOpened(), 'timestamp': datetime.now().isoformat()}), 200


if __name__ == '__main__':
    create_tables()
    print("Server running at http://localhost:5000")
    try:
        app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
    finally:
        release_camera()
