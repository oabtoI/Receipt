"""The web server: three pages, and the endpoints that they talk to."""

import uuid
from pathlib import Path
from typing import Annotated, Literal

import redis
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import limits, risk, store
from app.orders import DEMO_TODAY
from app.pipeline import handle_message
from app.rules import RISK_THRESHOLD
from app.shop import KEEP_SECONDS, REDIS_URL, LocalShop, OnlineShop, Shop

app = FastAPI()
PAGES = Path(__file__).parent / "pages"
app.mount("/static", StaticFiles(directory=PAGES / "static"))

# Online there is a database, and every visitor has their own shop in it. See shop.py.
database = redis.from_url(REDIS_URL, decode_responses=True) if REDIS_URL else None
local_shop = LocalShop()


def get_shop(request: Request, response: Response) -> Shop:
    """The shop this request belongs to. Online, a random id in a cookie says which."""
    if database is None:
        return local_shop
    try:
        visitor = str(uuid.UUID(request.cookies.get("visitor", "")))
    except ValueError:  # no cookie yet, or one that we didn't make
        visitor = str(uuid.uuid4())
    response.set_cookie("visitor", visitor, max_age=KEEP_SECONDS, secure=True, httponly=True, samesite="lax")
    return OnlineShop(database, visitor)


# FastAPI calls get_shop for every endpoint that has a parameter of this type.
VisitorShop = Annotated[Shop, Depends(get_shop)]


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
def chat(body: ChatRequest, request: Request, shop: VisitorShop):
    if database is not None:
        # Vercel fills in both headers itself, so a visitor can't fake them.
        address = request.headers.get("x-real-ip", "unknown")
        country = request.headers.get("x-vercel-ip-country", "")
        if refusal := limits.refusal(database, address, country):
            return {"reply": refusal, "outcome": None, "order": None}
    # The risk score and rule are left out, because showing them to customers would teach a
    # manipulator how to avoid them. Only the store page has them.
    reply = handle_message(shop, body.conversation_id, body.message)
    return {"reply": reply.text, "outcome": reply.outcome, "order": reply.order}


@app.get("/demo/orders")
def demo_orders(shop: VisitorShop):
    """The made-up orders, so visitors have something to try. A real store must not have this."""
    return {"today": DEMO_TODAY, "orders": shop.orders()}


@app.get("/demo/warm-up")
def warm_up():
    """Load the model while the visitor is still typing, so their first message isn't slow."""
    risk.load_model()
    return {"ok": True}


# There is no login. On your own computer, anyone who can open the app can use these two. Online,
# visitors only reach their own shop. A real store would need a login.
@app.get("/store/requests")
def store_requests(shop: VisitorShop):
    return {
        "threshold": RISK_THRESHOLD,
        "rules": [{"rule": rule, "text": text} for rule, text in store.RULES.items()],
        "requests": store.list_requests(shop),
    }


@app.post("/store/requests/{request_id}")
def store_action(request_id: str, body: StaffAction, shop: VisitorShop):
    try:
        store.act(shop, request_id, body.action)
    except store.NotAllowed as error:
        raise HTTPException(status_code=409, detail=str(error))
    return {"ok": True}
