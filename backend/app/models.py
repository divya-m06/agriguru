from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Text, DateTime
from app.db import Base


class PredictionRecord(Base):
    """Database model storing historical predictions."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    model = Column(String(64), nullable=False, index=True)
    input_json = Column(Text, nullable=False)
    output_json = Column(Text, nullable=False)  # Grad-CAM images excluded
    model_version = Column(String(32), nullable=False, default="1.0.0")

    def to_dict(self):
        import json
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "model": self.model,
            "input": json.loads(self.input_json) if self.input_json else {},
            "output": json.loads(self.output_json) if self.output_json else {},
            "model_version": self.model_version,
        }
