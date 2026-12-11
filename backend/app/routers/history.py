import json
from datetime import timezone
from typing import Literal, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc
from app.db import get_db
from app.models import PredictionRecord
from app.schemas.history import HistoryListResponse, HistoryItem, HistoryDeleteResponse
from app.errors import NotFoundException

router = APIRouter(prefix="/history", tags=["Prediction History"])


def _iso_utc(dt) -> str:
    """SQLite drops tzinfo; values are stored in UTC, so label them as such."""
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


@router.get(
    "",
    response_model=HistoryListResponse,
    summary="List Prediction History",
    description="Retrieve paginated historical prediction records, ordered newest first with optional model filtering.",
)
def get_history(
    model: Optional[Literal["crop_recommendation", "fertilizer_recommendation", "yield_prediction", "disease_detection"]] = Query(
        None, description="Filter by model key"
    ),
    limit: int = Query(20, ge=1, le=100, description="Page limit"),
    offset: int = Query(0, ge=0, description="Offset index"),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    query = db.query(PredictionRecord)
    if model:
        query = query.filter(PredictionRecord.model == model)

    total = query.count()
    records = query.order_by(desc(PredictionRecord.id)).offset(offset).limit(limit).all()

    items = []
    for r in records:
        try:
            inp = json.loads(r.input_json) if r.input_json else {}
        except Exception:
            inp = {}
        try:
            out = json.loads(r.output_json) if r.output_json else {}
        except Exception:
            out = {}

        items.append(
            HistoryItem(
                id=r.id,
                created_at=_iso_utc(r.created_at),
                model=r.model,
                input=inp,
                output=out,
                model_version=r.model_version,
            )
        )

    return HistoryListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/{record_id}",
    response_model=HistoryDeleteResponse,
    summary="Delete Historical Prediction",
    description="Deletes a specific prediction log record by ID.",
)
def delete_history_item(
    record_id: int,
    db: Session = Depends(get_db),
) -> HistoryDeleteResponse:
    record = db.query(PredictionRecord).filter(PredictionRecord.id == record_id).first()
    if not record:
        raise NotFoundException(f"Prediction record with ID {record_id} does not exist.")

    db.delete(record)
    db.commit()

    return HistoryDeleteResponse(
        success=True,
        id=record_id,
        message=f"Prediction record #{record_id} deleted successfully.",
    )
