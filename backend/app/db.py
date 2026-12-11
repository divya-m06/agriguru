import sys
import importlib.util
from pathlib import Path
from typing import Generator

# Enable Pure Python fallback for SQLAlchemy Cython modules to run safely under WDAC
class PurePythonOnlyFinder:
    def find_spec(self, fullname, path, target=None):
        if "sqlalchemy" in fullname and fullname.endswith("_cy"):
            for p in path or []:
                mod_name = fullname.split(".")[-1]
                py_path = Path(p) / f"{mod_name}.py"
                if py_path.exists():
                    return importlib.util.spec_from_file_location(fullname, str(py_path))
        return None

if not any(isinstance(f, PurePythonOnlyFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, PurePythonOnlyFinder())

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config import settings

# Resolve database URL
db_url = settings.DATABASE_URL
if db_url.startswith("sqlite:///"):
    sqlite_path = db_url.replace("sqlite:///", "")
    full_path = (settings.PROJECT_ROOT / sqlite_path).resolve()
    full_path.parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False}
    engine = create_engine(f"sqlite:///{full_path}", connect_args=connect_args)
else:
    engine = create_engine(db_url)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db() -> Generator:
    """Dependency that yields a database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Initialize database tables on application startup."""
    Base.metadata.create_all(bind=engine)
