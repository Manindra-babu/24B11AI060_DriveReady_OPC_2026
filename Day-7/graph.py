import os
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from tools import llm, MENU, save_order

class Order(BaseModel):
    """A cake order validated against Sweet Crumbs menu specifications."""
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Valid menu item")
    qty: int = Field(description="Quantity of items ordered", ge=1)
    date: str = Field(description="Pickup date as stated by customer")
    eggless: bool = Field(description="True if customer explicitly requested eggless, False otherwise")

class BakeryState(TypedDict, total=False):
    message: str
    order: dict
    approved: bool
    reply: str

extractor = llm.with_structured_output(Order)

def sales(state: BakeryState) -> dict:
    """Sales & Support Node: parse message, extract structured Order, compute total."""
    order = extractor.invoke(state["message"])
    return {"order": {**order.model_dump(), "total": MENU[order.item] * order.qty}}

def owner_approval(state: BakeryState) -> dict:
    """Human-in-the-Loop Node: pause execution and await owner sign-off."""
    decision = interrupt({"question": "Approve this order?", "order": state["order"]})
    return {"approved": str(decision).strip().lower() in ("yes", "y")}

def operations(state: BakeryState) -> dict:
    """Operations Node: persist confirmed order to disk and confirm fulfillment."""
    o = state["order"]
    orders_path = os.path.join(os.path.dirname(__file__), "data", "orders.csv")
    save_order(o, path=orders_path)
    return {"reply": f"Confirmed, {o['name']}! {o['qty']} x {o['item']} for {o['date']}, Rs {o['total']}."}

def decline(state: BakeryState) -> dict:
    """Decline Node: return polite cancellation without modifying orders storage."""
    return {"reply": "Sorry, we can't confirm this order right now. The owner will contact you shortly."}

def after_approval(state: BakeryState) -> str:
    """Routing edge based on owner approval flag."""
    return "operations" if state.get("approved") else "decline"

def build_approval_graph():
    """Builds and compiles the 4-node approval StateGraph."""
    builder = StateGraph(BakeryState)
    builder.add_node("sales", sales)
    builder.add_node("owner_approval", owner_approval)
    builder.add_node("operations", operations)
    builder.add_node("decline", decline)

    builder.add_edge(START, "sales")
    builder.add_edge("sales", "owner_approval")
    builder.add_conditional_edges(
        "owner_approval",
        after_approval,
        {"operations": "operations", "decline": "decline"}
    )
    builder.add_edge("operations", END)
    builder.add_edge("decline", END)

    return builder.compile(checkpointer=InMemorySaver())

graph = build_approval_graph()
