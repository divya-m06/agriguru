import json
from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc
from app.db import get_db
from app.models import PredictionRecord
from app.schemas.history import HistoryListResponse, HistoryItem, HistoryDeleteResponse
from app.errors import NotFoundException

router = APIRouter(prefix="/history", tags=["Prediction History"])


@router.get(
    "",
    response_model=HistoryListResponse,
    summary="List Prediction History",
    description="Retrieve paginated historical prediction records, ordered newest first with optional model filtering.",
)
def get_history(
    model: Optional[str] = Query(None, description="Filter history by model identifier (e.g. crop_recommendation)"),
    limit: int = Query(20, ge=1, le=100, description="Page limit"),
    offset: int = Query(0, ge=0, description="Offset index"),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    query = db.query(PredictionRecord)
    if model and not hasattr(model, "default"):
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
                created_at=r.created_at.isoformat() if r.created_at else "",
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
