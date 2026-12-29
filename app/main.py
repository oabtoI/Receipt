"""The web server: three pages, and the endpoints that they talk to."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import store
from app.orders import DEMO_TODAY, ORDERS
from app.pipeline import handle_message
from app.rules import RISK_THRESHOLD

app = FastAPI()
PAGES = Path(__file__).parent / "pages"
app.mount("/static", StaticFiles(directory=PAGES / "static"))


class ChatRequest(BaseModel):
    """The JSON the chat page sends. FastAPI rejects anything that doesn't fit."""

    conversation_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class StaffAction(BaseModel):
    """The JSON the store page sends."""

    action: Literal["approve", "deny", "flag", "unflag"]


@app.get("/")
def landing_page():
    return FileResponse(PAGES / "landing.html")


@app.get("/chat")
def chat_page():
    return FileResponse(PAGES / "chat.html")


@app.get("/store")
def store_page():
    return FileResponse(PAGES / "store.html")


@app.post("/chat")
def chat(request: ChatRequest):
    # The risk score and rule are left out, because showing them to customers would teach a
    # manipulator how to avoid them. Only the store page has them.
    reply = handle_message(request.conversation_id, request.message)
    return {"reply": reply.text, "outcome": reply.outcome, "order": reply.order}


@app.get("/demo/orders")
def demo_orders():
    """The made-up orders, so visitors have something to try. A real store must not have this."""
    return {"today": DEMO_TODAY, "orders": list(ORDERS.values())}


# There is no login, so anyone who can open the app can use these two. That is fine on your
# own computer, but a real store would need one.
@app.get("/store/requests")
def store_requests():
    return {
        "threshold": RISK_THRESHOLD,
        "rules": [{"rule": rule, "text": text} for rule, text in store.RULES.items()],
        "requests": store.list_requests(),
    }


@app.post("/store/requests/{request_id}")
def store_action(request_id: str, body: StaffAction):
    try:
        store.act(request_id, body.action)
    except store.NotAllowed as error:
        raise HTTPException(status_code=409, detail=str(error))
    return {"ok": True}
