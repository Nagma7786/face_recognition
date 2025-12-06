from sqlalchemy import Column, Integer, String, Boolean, DateTime, Enum, ForeignKey, LargeBinary
from sqlalchemy.sql import func
from database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(Enum('superadmin','branchadmin'), nullable=False)
    branch_id = Column(Integer, nullable=True)
    created_at = Column(DateTime, server_default=func.now())

class Branch(Base):
    __tablename__ = "branches"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(150))
    address = Column(String(255))
    created_at = Column(DateTime, server_default=func.now())

class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True, index=True)
    branch_id = Column(Integer, nullable=False)
    name = Column(String(150))
    url = Column(String(500), nullable=False)
    active = Column(Boolean, default=True)
    created_at = Column(DateTime, server_default=func.now())

class Employee(Base):
    __tablename__ = "employees"
    id = Column(Integer, primary_key=True, index=True)
    branch_id = Column(Integer, nullable=False)
    name = Column(String(150), nullable=False)
    employee_code = Column(String(100), unique=True)
    photo_path = Column(String(500))
    face_encoding = Column(LargeBinary)  
    created_at = Column(DateTime, server_default=func.now())

class Attendance(Base):
    __tablename__ = "attendance"
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(Integer, nullable=False)
    branch_id = Column(Integer, nullable=False)
    camera_id = Column(Integer, nullable=True)
    timestamp = Column(DateTime, nullable=False)
    status = Column(String(50), default='present')
    created_at = Column(DateTime, server_default=func.now())
