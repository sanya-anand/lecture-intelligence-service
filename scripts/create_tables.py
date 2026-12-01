import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db.models import Base
from app.db.session import sync_engine

Base.metadata.create_all(sync_engine)
print("Tables created.")
