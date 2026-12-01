import logging
from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langgraph.types import interrupt
from tools import llm, CATALOG, get_price, is_open, search_faq, save_order

log = logging.getLogger("team")


class Order(BaseModel):
    """Structured order baton validated against GreenLeaf Studio's catalog."""
    name: str = Field(description="Customer's first name")
    item: Literal["moss terrarium", "succulent bowl", "bonsai starter"] = Field(
        description="Catalog item"
    )
    qty: int = Field(description="Quantity ordered", ge=1)
    date: str = Field(description="Pickup or delivery date as stated by the customer")
    gift_wrap: bool = Field(
        default=False,
        description="True if the customer requested gift wrapping or a gift card, False otherwise",
    )


class OrderCheck(BaseModel):
    complete: bool = Field(
        description="True ONLY if name, item, quantity, and date are ALL clearly provided"
    )
    order: Optional[Order] = Field(
        default=None, description="Populated only when complete is true"
    )


SALES_PROMPT = """You are Sales & Support for GreenLeaf Urban Plant & Terrarium Studio.
Use get_price, is_open, and search_faq; never guess prices or policies.
If the customer wants to order, ensure you have name, item, quantity, date, and whether they want gift wrap.
Ask for anything missing. When an order is complete, tell them the total and that the owner will confirm it. Keep replies under 60 words."""

sales_agent = create_agent(
    model=llm,
    tools=[get_price, is_open, search_faq],
    system_prompt=SALES_PROMPT,
)
checker = llm.with_structured_output(OrderCheck)


def sales(state: dict) -> dict:
    """Sales & Support agent: handles customer Q&A and extracts a complete Order baton."""
    result = sales_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"],
    }
    try:
        check = checker.invoke(state["message"])
        if check and check.complete and check.order:
            o = check.order.model_dump()
            o["total"] = CATALOG[o["item"]] * o["qty"]
            update["order"] = o
    except Exception as e:
        log.warning("sales: OrderCheck skipped/incomplete (%s)", e)
    log.info("sales: order=%s", update.get("order"))
    return update


def marketing(state: dict) -> dict:
    """Marketing agent: drafts warm Instagram posts for the owner (no publishing tools)."""
    post = llm.invoke(
        [
            (
                "system",
                "You write short, inviting Instagram posts for GreenLeaf Urban Plant & Terrarium Studio. "
                "Keep it under 40 words. Never invent prices or discounts the owner did not provide.",
            ),
            ("human", state["message"]),
        ]
    ).content
    log.info("marketing: draft post written")
    return {
        "post": post,
        "reply": "Draft post for your review:\n" + post,
        "done": state.get("done", []) + ["marketing"],
    }


def owner_approval(state: dict) -> dict:
    """Human-in-the-loop gate: pauses graph until the studio owner approves or declines."""
    decision = interrupt({"question": "Approve this order?", "order": state["order"]})
    approved = str(decision).strip().lower() in ("yes", "y")
    log.info("owner_approval: approved=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Operations agent: persists approved order to CSV and generates an invoice."""
    o = state["order"]
    save_order(o)
    invoice = (
        f"INVOICE · GreenLeaf Urban Plant & Terrarium Studio\n"
        f"{o['name']} · {o['qty']} x {o['item']}"
        f"{' (with gift wrap)' if o['gift_wrap'] else ''} · {o['date']}\n"
        f"Total: Rs {o['total']}"
    )
    log.info("operations: saved and invoiced Rs %s", o["total"])
    return {
        "invoice": invoice,
        "reply": f"Confirmed, {o['name']}!\n{invoice}",
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    """Decline node: polite cancellation when owner rejects an order."""
    log.info("decline: owner said no")
    return {
        "reply": "Sorry, we can't confirm this order right now. The studio owner will reach out shortly."
    }
