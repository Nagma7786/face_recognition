import cv2, threading, time
from face_engine import FaceEngine
from database import SessionLocal
from models import Attendance, Employee, Camera
from datetime import datetime

face_engine = FaceEngine()
running_streams = {}  

def mark_attendance_db(employee_id, branch_id, camera_id):
    session = SessionLocal()
    try:
       
        today = datetime.now().date()
        recent = session.query(Attendance).filter(
            Attendance.employee_id==employee_id,
            Attendance.branch_id==branch_id
        ).order_by(Attendance.timestamp.desc()).first()
        if recent and recent.timestamp.date() == today:
            return False
        entry = Attendance(employee_id=employee_id, branch_id=branch_id, camera_id=camera_id, timestamp=datetime.now())
        session.add(entry)
        session.commit()
        return True
    finally:
        session.close()

def stream_worker(camera_record):
    """
    camera_record: dict with id, url, branch_id
    loop reading frames -> run face_engine.recognize_frame -> mark attendance
    """
    cam_id = camera_record['id']
    url = camera_record['url']
    branch_id = camera_record['branch_id']
    print(f"[stream_worker] starting for camera {cam_id}")
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"[stream_worker] cannot open camera {cam_id} url {url}")
        return

    while running_streams.get(cam_id, False):
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.5)
            continue

       
        small = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
        matches = face_engine.recognize_frame(small)
       
        for m in matches:
            emp_id = m['employee_id']
            marked = mark_attendance_db(emp_id, branch_id, cam_id)
            if marked:
                print(f"Marked attendance for employee {emp_id} at camera {cam_id}")
        
        time.sleep(0.5)
    cap.release()
    print(f"[stream_worker] stopped for camera {cam_id}")

def start_camera_stream(camera_obj):
    """
    camera_obj is a DB Camera object or dict with id/url/branch_id
    """
    cam_id = camera_obj['id']
    if running_streams.get(cam_id, False):
        return False
    running_streams[cam_id] = True
    t = threading.Thread(target=stream_worker, args=(camera_obj,), daemon=True)
    t.start()
    return True

def stop_camera_stream(camera_id):
    running_streams[camera_id] = False
    return True
