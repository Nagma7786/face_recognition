"""
Automated Attendance System for IP Camera
Continuously monitors IP camera and marks attendance automatically
Designed for wall-mounted cameras at entrance/classroom
"""

import cv2
import requests
import base64
import time
from datetime import datetime, timedelta
import json
import os
import logging
from threading import Thread
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('attendance_system.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class AutomatedAttendanceSystem:
    def __init__(self, config_file='camera_config.json'):
        """Initialize the automated attendance system"""
        self.config_file = config_file
        self.load_config()
        
        self.running = False
        self.camera = None
        self.last_attendance = {}  # Track when each person was last marked
        self.detection_count = 0
        self.attendance_today = set()
        
    def load_config(self):
        """Load configuration from file"""
        default_config = {
            "camera_url": "http://192.168.1.100:8080/video",
            "camera_name": "Main Entrance",
            "api_url": "http://localhost:5000",
            "recognition_interval": 5,  # seconds between checks
            "attendance_cooldown": 480,  # 8 hours (once per day effectively)
            "min_face_size": 50,  # minimum face size in pixels
            "confidence_threshold": 0.6,  # face recognition confidence
            "save_snapshots": True,  # save images of detected faces
            "snapshot_dir": "attendance_snapshots"
        }
        
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                loaded_config = json.load(f)
                default_config.update(loaded_config)
        else:
            # Save default config
            with open(self.config_file, 'w') as f:
                json.dump(default_config, f, indent=2)
        
        self.config = default_config
        
        # Create snapshot directory if needed
        if self.config['save_snapshots']:
            os.makedirs(self.config['snapshot_dir'], exist_ok=True)
    
    def connect_camera(self):
        """Connect to IP camera with retry logic"""
        max_retries = 5
        retry_delay = 5
        
        for attempt in range(max_retries):
            try:
                logger.info(f"Connecting to camera: {self.config['camera_url']} (Attempt {attempt + 1}/{max_retries})")
                
                # Try to open camera
                self.camera = cv2.VideoCapture(self.config['camera_url'])
                
                # Test if camera opened successfully
                if self.camera.isOpened():
                    ret, frame = self.camera.read()
                    if ret and frame is not None:
                        logger.info(f"✓ Camera connected successfully: {self.config['camera_name']}")
                        return True
                
                self.camera.release()
                logger.warning(f"Failed to open camera, retrying in {retry_delay}s...")
                time.sleep(retry_delay)
                
            except Exception as e:
                logger.error(f"Camera connection error: {e}")
                time.sleep(retry_delay)
        
        logger.error("Failed to connect to camera after all retries")
        return False
    
    def capture_frame(self):
        """Capture a frame from the camera"""
        if not self.camera or not self.camera.isOpened():
            if not self.connect_camera():
                return None
        
        ret, frame = self.camera.read()
        
        if not ret or frame is None:
            logger.warning("Failed to capture frame, attempting reconnection...")
            self.camera.release()
            if self.connect_camera():
                ret, frame = self.camera.read()
            else:
                return None
        
        return frame if ret else None
    
    def encode_frame(self, frame):
        """Encode frame to base64 for API"""
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        return f'data:image/jpeg;base64,{img_base64}'
    
    def recognize_faces(self, frame):
        """Send frame to backend for face recognition"""
        try:
            image_data = self.encode_frame(frame)
            
            response = requests.post(
                f"{self.config['api_url']}/recognize",
                json={'image': image_data},
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Recognition API error: {response.status_code}")
                return None
                
        except requests.exceptions.Timeout:
            logger.error("Recognition request timed out")
            return None
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to backend API - is Flask running?")
            return None
        except Exception as e:
            logger.error(f"Recognition error: {e}")
            return None
    
    def should_mark_attendance(self, name):
        """Check if we should mark attendance for this person"""
        if name == "Unknown":
            return False
        
        now = datetime.now()
        cooldown_seconds = self.config['attendance_cooldown'] * 60
        
        # Check if person was detected recently
        if name in self.last_attendance:
            time_diff = (now - self.last_attendance[name]).total_seconds()
            if time_diff < cooldown_seconds:
                return False
        
        return True
    
    def mark_attendance(self, name, frame=None):
        """Mark attendance for a person"""
        try:
            response = requests.post(
                f"{self.config['api_url']}/log-attendance",
                json={'name': name, 'location': self.config['camera_name']},
                timeout=5
            )
            
            if response.status_code == 200:
                self.last_attendance[name] = datetime.now()
                self.attendance_today.add(name)
                
                logger.info(f"✓ ATTENDANCE MARKED: {name} at {self.config['camera_name']}")
                
                # Save snapshot if enabled
                if self.config['save_snapshots'] and frame is not None:
                    self.save_snapshot(name, frame)
                
                return True
            else:
                logger.error(f"Failed to mark attendance for {name}")
                return False
                
        except Exception as e:
            logger.error(f"Error marking attendance: {e}")
            return False
    
    def save_snapshot(self, name, frame):
        """Save snapshot of detected person"""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{self.config['snapshot_dir']}/{name}_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            logger.info(f"Snapshot saved: {filename}")
        except Exception as e:
            logger.error(f"Failed to save snapshot: {e}")
    
    def process_frame(self, frame):
        """Process a single frame for face recognition"""
        result = self.recognize_faces(frame)
        
        if not result or not result.get('success'):
            return
        
        faces = result.get('faces', [])
        
        if not faces:
            return
        
        # Process each detected face
        detected_names = []
        for face in faces:
            name = face.get('name', 'Unknown')
            
            if name != 'Unknown':
                detected_names.append(name)
                
                if self.should_mark_attendance(name):
                    self.mark_attendance(name, frame)
                else:
                    logger.debug(f"Skipped (cooldown): {name}")
        
        if detected_names:
            logger.info(f"Detected: {', '.join(detected_names)}")
    
    def monitoring_loop(self):
        """Main monitoring loop"""
        logger.info("="*70)
        logger.info(f"Starting automated monitoring: {self.config['camera_name']}")
        logger.info(f"Camera: {self.config['camera_url']}")
        logger.info(f"Recognition interval: {self.config['recognition_interval']}s")
        logger.info(f"Attendance cooldown: {self.config['attendance_cooldown']} minutes")
        logger.info("="*70)
        
        last_recognition = 0
        frame_count = 0
        
        while self.running:
            try:
                # Capture frame
                frame = self.capture_frame()
                
                if frame is None:
                    logger.warning("No frame captured, waiting...")
                    time.sleep(5)
                    continue
                
                frame_count += 1
                current_time = time.time()
                
                # Check if it's time to recognize faces
                if current_time - last_recognition >= self.config['recognition_interval']:
                    logger.debug(f"Processing frame {frame_count}...")
                    self.process_frame(frame)
                    last_recognition = current_time
                    self.detection_count += 1
                
                # Small delay to prevent excessive CPU usage
                time.sleep(0.1)
                
            except KeyboardInterrupt:
                logger.info("Monitoring interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(5)
    
    def start(self):
        """Start the automated attendance system"""
        if self.running:
            logger.warning("System is already running")
            return
        
        # Connect to camera
        if not self.connect_camera():
            logger.error("Failed to connect to camera. Cannot start system.")
            return False
        
        self.running = True
        
        # Start monitoring in a thread
        monitor_thread = Thread(target=self.monitoring_loop, daemon=True)
        monitor_thread.start()
        
        logger.info("✓ Automated attendance system started successfully")
        
        # Keep main thread alive and show status
        try:
            while self.running:
                time.sleep(60)  # Status update every minute
                logger.info(f"Status: Active | Detections: {self.detection_count} | Present today: {len(self.attendance_today)}")
        except KeyboardInterrupt:
            self.stop()
    
    def stop(self):
        """Stop the system"""
        logger.info("Stopping automated attendance system...")
        self.running = False
        
        if self.camera:
            self.camera.release()
        
        logger.info("="*70)
        logger.info("SESSION SUMMARY")
        logger.info("="*70)
        logger.info(f"Camera: {self.config['camera_name']}")
        logger.info(f"Total detections: {self.detection_count}")
        logger.info(f"People marked present today: {len(self.attendance_today)}")
        if self.attendance_today:
            logger.info(f"Attendance list: {', '.join(sorted(self.attendance_today))}")
        logger.info("="*70)
    
    def print_status(self):
        """Print current system status"""
        print("\n" + "="*70)
        print("AUTOMATED ATTENDANCE SYSTEM - STATUS")
        print("="*70)
        print(f"Camera: {self.config['camera_name']}")
        print(f"Location: {self.config['camera_url']}")
        print(f"Status: {'RUNNING' if self.running else 'STOPPED'}")
        print(f"Detections today: {self.detection_count}")
        print(f"Present today: {len(self.attendance_today)} people")
        if self.attendance_today:
            print(f"Names: {', '.join(sorted(self.attendance_today))}")
        print("="*70 + "\n")


def setup_new_camera():
    """Interactive setup for new camera"""
    print("\n" + "="*70)
    print("CAMERA CONFIGURATION SETUP")
    print("="*70 + "\n")
    
    config = {}
    
    print("Camera Setup Examples:")
    print("  Webcam: 0")
    print("  IP Webcam (Android): http://192.168.1.100:8080/video")
    print("  RTSP Camera: rtsp://username:password@192.168.1.100:554/stream")
    print()
    
    config['camera_url'] = input("Enter camera URL [0]: ").strip() or "0"
    
    if config['camera_url'] == "0":
        config['camera_url'] = 0
    
    config['camera_name'] = input("Enter camera location (e.g., Main Entrance, Classroom A): ").strip() or "Main Entrance"
    config['api_url'] = input("Backend API URL [http://localhost:5000]: ").strip() or "http://localhost:5000"
    
    try:
        config['recognition_interval'] = int(input("Recognition interval in seconds [5]: ").strip() or "5")
        config['attendance_cooldown'] = int(input("Attendance cooldown in minutes [480]: ").strip() or "480")
    except ValueError:
        config['recognition_interval'] = 5
        config['attendance_cooldown'] = 480
    
    config['save_snapshots'] = input("Save attendance snapshots? (y/n) [y]: ").strip().lower() != 'n'
    config['snapshot_dir'] = "attendance_snapshots"
    
    # Save config
    with open('camera_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("\n✓ Configuration saved to camera_config.json")
    return config


def main():
    """Main entry point"""
    print("\n" + "="*70)
    print("  🎓 AUTOMATED ATTENDANCE SYSTEM")
    print("  For wall-mounted IP cameras at entrance/classroom")
    print("="*70 + "\n")
    
    # Check if config exists
    if not os.path.exists('camera_config.json'):
        print("No configuration found. Running setup...\n")
        setup_new_camera()
    
    # Create and start system
    system = AutomatedAttendanceSystem()
    
    print("\nStarting system...")
    print("Press Ctrl+C to stop\n")
    
    try:
        system.start()
    except KeyboardInterrupt:
        print("\n")
        system.stop()
    except Exception as e:
        logger.error(f"System error: {e}")
        system.stop()


if __name__ == "__main__":
    main()