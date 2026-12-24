"""Writes the API's description, which `npm run types` turns into src/schema.ts."""

import json
import sys
from pathlib import Path

from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).parents[1]))

from film.api.app import create_app
from film.pipeline.store import LocalStore

app = create_app(LocalStore(Path()), create_engine("sqlite://"), team_id=1)
Path(sys.argv[1]).write_text(json.dumps(app.openapi()), encoding="utf-8")
