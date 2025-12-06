import cv2
import requests
import base64
import time
from datetime import datetime, timedelta
import json

class AttendanceMonitor:
    def __init__(self, camera_source=0, api_url='http://localhost:5000'):
        self.camera_source = camera_source
        self.api_url = api_url
        self.last_attendance = {}
        self.cooldown_minutes = 30  # Don't mark same person twice within 30 min
        self.recognition_interval = 3  # Check every 3 seconds
        self.running = False
        
    def connect_camera(self):
        """Connect to IP camera or webcam"""
        print(f"Connecting to camera: {self.camera_source}")
        
        # Try to connect to camera
        if isinstance(self.camera_source, int):
            # Webcam
            self.cap = cv2.VideoCapture(self.camera_source)
        else:
            # IP Camera
            self.cap = cv2.VideoCapture(self.camera_source)
        
        if not self.cap.isOpened():
            print("❌ Failed to open camera")
            return False
        
        print("✓ Camera connected successfully")
        return True
    
    def capture_frame(self):
        """Capture a single frame from camera"""
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame
    
    def encode_frame(self, frame):
        """Encode frame to base64"""
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        return f'data:image/jpeg;base64,{img_base64}'
    
    def recognize_faces(self, frame):
        """Send frame to backend for recognition"""
        try:
            image_data = self.encode_frame(frame)
            
            response = requests.post(
                f'{self.api_url}/recognize',
                json={'image': image_data},
                timeout=10
            )
            
            if response.ok:
                return response.json()
            else:
                print(f"Recognition failed: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error in recognition: {e}")
            return None
    
    def should_mark_attendance(self, name):
        """Check if we should mark attendance for this person"""
        if name == "Unknown":
            return False
        
        now = datetime.now()
        
        # Check if person was detected recently
        if name in self.last_attendance:
            time_diff = now - self.last_attendance[name]
            if time_diff.total_seconds() < (self.cooldown_minutes * 60):
                minutes_ago = int(time_diff.total_seconds() / 60)
                print(f"⏭️  {name} already marked ({minutes_ago} min ago)")
                return False
        
        return True
    
    def mark_attendance(self, name):
        """Mark attendance for a person"""
        try:
            response = requests.post(
                f'{self.api_url}/log-attendance',
                json={'name': name},
                timeout=5
            )
            
            if response.ok:
                self.last_attendance[name] = datetime.now()
                print(f"✓ Attendance marked for: {name}")
                return True
            else:
                print(f"Failed to mark attendance for {name}")
                return False
                
        except Exception as e:
            print(f"Error marking attendance: {e}")
            return False
    
    def display_frame(self, frame, faces=None):
        """Display frame with detection boxes"""
        display_frame = frame.copy()
        
        if faces:
            for face in faces:
                name = face['name']
                loc = face['location']
                top, right, bottom, left = loc
                
                # Draw rectangle
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                
                # Draw name
                cv2.rectangle(display_frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(display_frame, name, (left + 6, bottom - 6),
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        # Add timestamp and info
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(display_frame, timestamp, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(display_frame, f"Monitoring Active", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Attendance Monitor - Press Q to quit', display_frame)
    
    def start_monitoring(self):
        """Start the monitoring loop"""
        if not self.connect_camera():
            return
        
        self.running = True
        print("\n" + "="*60)
        print("🎥 ATTENDANCE MONITORING STARTED")
        print("="*60)
        print(f"Camera: {self.camera_source}")
        print(f"Recognition Interval: {self.recognition_interval} seconds")
        print(f"Attendance Cooldown: {self.cooldown_minutes} minutes")
        print("\nPress 'Q' to quit")
        print("="*60 + "\n")
        
        last_recognition = time.time()
        frame_count = 0
        
        try:
            while self.running:
                frame = self.capture_frame()
                
                if frame is None:
                    print("Failed to capture frame")
                    time.sleep(1)
                    continue
                
                frame_count += 1
                current_time = time.time()
                
                # Perform recognition at intervals
                if current_time - last_recognition >= self.recognition_interval:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Analyzing frame {frame_count}...")
                    
                    result = self.recognize_faces(frame)
                    
                    if result and result.get('success'):
                        faces = result.get('faces', [])
                        
                        if faces:
                            print(f"Detected {len(faces)} face(s):")
                            
                            for face in faces:
                                name = face['name']
                                print(f"  - {name}")
                                
                                if self.should_mark_attendance(name):
                                    self.mark_attendance(name)
                        else:
                            print("No faces detected")
                        
                        # Display the annotated frame
                        self.display_frame(frame, faces)
                    else:
                        self.display_frame(frame)
                    
                    last_recognition = current_time
                else:
                    # Just display the frame
                    self.display_frame(frame)
                
                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nStopping monitoring...")
                    break
                
        except KeyboardInterrupt:
            print("\n\nMonitoring interrupted by user")
        finally:
            self.stop_monitoring()
    
    def stop_monitoring(self):
        """Stop monitoring and cleanup"""
        self.running = False
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("📊 MONITORING SESSION SUMMARY")
        print("="*60)
        print(f"Total people marked present: {len(self.last_attendance)}")
        if self.last_attendance:
            print("\nAttendance marked for:")
            for name, timestamp in self.last_attendance.items():
                print(f"  ✓ {name} at {timestamp.strftime('%H:%M:%S')}")
        print("="*60 + "\n")


def main():
    print("\n" + "="*60)
    print("  🎓 AUTOMATIC ATTENDANCE SYSTEM")
    print("="*60 + "\n")
    
    print("Camera Options:")
    print("  0  - Default webcam")
    print("  1  - Secondary webcam")
    print("  Or enter IP camera URL (e.g., http://192.168.1.100:8080/video)")
    print()
    
    camera_input = input("Enter camera source [0]: ").strip() or "0"
    
    # Determine camera source
    try:
        camera_source = int(camera_input)
    except ValueError:
        camera_source = camera_input
    
    # Get settings
    try:
        interval = int(input("Recognition interval in seconds [3]: ").strip() or "3")
        cooldown = int(input("Attendance cooldown in minutes [30]: ").strip() or "30")
    except ValueError:
        interval = 3
        cooldown = 30
    
    # Create and start monitor
    monitor = AttendanceMonitor(camera_source=camera_source)
    monitor.recognition_interval = interval
    monitor.cooldown_minutes = cooldown
    
    print("\nStarting monitoring...")
    print("Make sure Flask backend is running on http://localhost:5000\n")
    time.sleep(2)
    
    monitor.start_monitoring()


if __name__ == "__main__":
    main()