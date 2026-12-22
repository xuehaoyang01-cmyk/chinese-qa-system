import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from service import QA


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=200)
    top_k: int = Field(default=3, ge=1, le=5, strict=True)


def create_app(factory=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.qa = factory() if factory else QA.load(os.getenv("QA_MODEL_DIR"))
        yield

    app = FastAPI(title="问简 · Chinese QA", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/api/status")
    def status():
        return app.state.qa.status()

    @app.post("/api/ask")
    def ask(query: Query):
        return app.state.qa.ask(query.question, query.top_k)

    return app


app = create_app()
