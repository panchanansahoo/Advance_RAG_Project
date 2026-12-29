"""AWS Lambda entry point wrapping the FastAPI app behind API Gateway via Mangum."""

from __future__ import annotations

from mangum import Mangum

from backend.main import app

# lifespan="off" keeps Lambda cold starts predictable and avoids background
# tasks surviving after a frozen execution environment returns.
handler = Mangum(app, lifespan="off")
