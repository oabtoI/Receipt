"""The web server: one page, and one endpoint that the page sends messages to."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.pipeline import handle_message

app = FastAPI()
PAGE = Path(__file__).parent / "index.html"


class ChatRequest(BaseModel):
    """The JSON the page sends. FastAPI rejects anything that doesn't fit."""

    conversation_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


@app.get("/")
def page():
    return FileResponse(PAGE)


@app.post("/chat")
def chat(request: ChatRequest):
    # Only the reply goes back. The risk score and rule stay in the log, because showing
    # them to customers would teach a manipulator how to avoid them.
    return {"reply": handle_message(request.conversation_id, request.message)}
