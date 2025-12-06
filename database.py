from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json

db = SQLAlchemy()

class Employee(db.Model):
    """Employee model for storing registered employees"""
    __tablename__ = 'employees'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(100), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, index=True)
    phone = db.Column(db.String(20))
    department = db.Column(db.String(50), index=True)
    position = db.Column(db.String(50))
    face_encoding = db.Column(db.Text)  # Stored as JSON string
    photo_path = db.Column(db.String(200))
    registered_date = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True, index=True)
    
    # Relationships
    attendance_records = db.relationship('Attendance', backref='employee', lazy=True, cascade='all, delete-orphan')
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email,
            'phone': self.phone,
            'department': self.department,
            'position': self.position,
            'registered_date': self.registered_date.isoformat() if self.registered_date else None,
            'is_active': self.is_active
        }
    
    def __repr__(self):
        return f'<Employee {self.name}>'

class Attendance(db.Model):
    """Attendance records for employees"""
    __tablename__ = 'attendance'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    employee_id = db.Column(db.Integer, db.ForeignKey('employees.id', ondelete='CASCADE'), nullable=False, index=True)
    date = db.Column(db.Date, nullable=False, index=True)
    first_seen = db.Column(db.DateTime, nullable=False)
    last_seen = db.Column(db.DateTime, nullable=False)
    location = db.Column(db.String(100))
    detection_count = db.Column(db.Integer, default=1)
    status = db.Column(db.String(20), default='Present')  # Present, Late, Absent
    
    # Create composite index for faster queries
    __table_args__ = (
        db.Index('idx_employee_date', 'employee_id', 'date'),
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'employee_id': self.employee_id,
            'employee_name': self.employee.name if self.employee else 'Unknown',
            'date': self.date.isoformat(),
            'first_seen': self.first_seen.isoformat(),
            'last_seen': self.last_seen.isoformat(),
            'location': self.location,
            'detection_count': self.detection_count,
            'status': self.status
        }
    
    def __repr__(self):
        return f'<Attendance {self.employee.name if self.employee else "Unknown"} on {self.date}>'

class Camera(db.Model):
    """IP Camera configuration"""
    __tablename__ = 'cameras'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(100), nullable=False, index=True)
    url = db.Column(db.String(500), nullable=False)
    location = db.Column(db.String(100))
    camera_type = db.Column(db.String(20))  # webcam, ip_camera, rtsp
    is_active = db.Column(db.Boolean, default=True, index=True)
    added_date = db.Column(db.DateTime, default=datetime.utcnow)
    last_connected = db.Column(db.DateTime)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'url': self.url,
            'location': self.location,
            'camera_type': self.camera_type,
            'is_active': self.is_active,
            'added_date': self.added_date.isoformat() if self.added_date else None,
            'last_connected': self.last_connected.isoformat() if self.last_connected else None
        }
    
    def __repr__(self):
        return f'<Camera {self.name}>'

class SystemLog(db.Model):
    """System activity logs"""
    __tablename__ = 'system_logs'
    
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    log_type = db.Column(db.String(50), index=True)  # registration, attendance, camera, system
    action = db.Column(db.String(100))
    details = db.Column(db.Text)
    user = db.Column(db.String(100))
    
    def to_dict(self):
        return {
            'id': self.id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'log_type': self.log_type,
            'action': self.action,
            'details': self.details,
            'user': self.user
        }
    
    def __repr__(self):
        return f'<SystemLog {self.action} at {self.timestamp}>'