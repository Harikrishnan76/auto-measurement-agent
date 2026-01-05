"""Database models and connection for TailorAI MySQL integration."""

import os
from datetime import datetime
from typing import Optional
from sqlalchemy import create_engine, Column, String, Float, DateTime, Text, JSON, ForeignKey, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.pool import QueuePool

# Load environment variables first
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Load database URL from environment
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://root:Harish%4026@localhost:3306/tailorai1",
)


def _create_db_engine(database_url: str):
    """Create a SQLAlchemy engine appropriate for the configured backend."""

    echo = os.getenv("DEBUG", "false").lower() == "true"

    # SQLite (local/dev): do not force QueuePool; allow multi-thread access.
    if database_url.strip().lower().startswith("sqlite"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            echo=echo,
        )

    # MySQL (default): use connection pooling.
    return create_engine(
        database_url,
        poolclass=QueuePool,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,  # Enable connection health checks
        echo=echo,
    )


# Create engine with backend-appropriate settings
engine = _create_db_engine(DATABASE_URL)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for models
Base = declarative_base()


class Customer(Base):
    """Customer model for storing customer information."""
    
    __tablename__ = "customers"
    
    id = Column(String(36), primary_key=True)  # UUID
    name = Column(String(255), nullable=True)
    phone = Column(String(50), nullable=True)
    email = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    measurements = relationship("Measurement", back_populates="customer", cascade="all, delete-orphan")
    
    def to_dict(self):
        return {
            "customer_id": self.id,
            "name": self.name,
            "phone": self.phone,
            "email": self.email,
            "created_at": self.created_at.isoformat() + "Z" if self.created_at else None,
            "updated_at": self.updated_at.isoformat() + "Z" if self.updated_at else None,
        }


class Measurement(Base):
    """Measurement model for storing body measurements."""
    
    __tablename__ = "measurements"
    
    id = Column(String(36), primary_key=True)  # UUID
    customer_id = Column(String(36), ForeignKey("customers.id"), nullable=False)
    
    # Calibration data
    known_height_cm = Column(Float, nullable=True)
    cm_per_pixel = Column(Float, nullable=True)
    calibration_quality = Column(String(50), nullable=True)
    
    # Measurements stored as JSON
    upper_body = Column(JSON, nullable=True)
    torso = Column(JSON, nullable=True)
    lower_body = Column(JSON, nullable=True)
    full_body = Column(JSON, nullable=True)
    
    # Quality metrics
    overall_confidence = Column(Float, nullable=True)
    quality_level = Column(String(50), nullable=True)
    
    # Image references
    front_image = Column(String(255), nullable=True)
    side_image = Column(String(255), nullable=True)
    back_image = Column(String(255), nullable=True)
    
    # Landmarks stored as JSON (optional, can be large)
    landmarks_front = Column(JSON, nullable=True)
    landmarks_side = Column(JSON, nullable=True)
    landmarks_back = Column(JSON, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    customer = relationship("Customer", back_populates="measurements")
    
    def to_dict(self):
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "timestamp": self.created_at.isoformat() + "Z" if self.created_at else None,
            "calibration": {
                "known_height_cm": self.known_height_cm,
                "cm_per_pixel": self.cm_per_pixel,
                "quality": self.calibration_quality,
            },
            "measurements": {
                "upper_body": self.upper_body or {},
                "torso": self.torso or {},
                "lower_body": self.lower_body or {},
                "full_body": self.full_body or {},
            },
            "quality": {
                "overall_confidence": self.overall_confidence,
                "quality_level": self.quality_level,
            },
            "images": {
                "front": self.front_image,
                "side": self.side_image,
                "back": self.back_image,
            },
        }


class MeasurementRecord(Base):
    """Generic measurement record for /save_measurements endpoint."""
    
    __tablename__ = "measurement_records"
    
    id = Column(String(36), primary_key=True)  # UUID
    measurements = Column(JSON, nullable=False)
    meta = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.created_at.isoformat() + "Z" if self.created_at else None,
            "measurements": self.measurements,
            "meta": self.meta,
        }


# Database dependency for FastAPI
def get_db():
    """Dependency to get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)


def drop_db():
    """Drop all database tables (use with caution!)."""
    Base.metadata.drop_all(bind=engine)
