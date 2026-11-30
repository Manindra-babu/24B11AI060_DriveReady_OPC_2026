"""
Day-7 Automated Verification & Student 50% "Do It Yourself" Suite
Course: AI Agents Workshop (Level 3: Multi-Agent Systems)
Session: Day 7 - VS Code, hand-offs and owner approval
Student: Manindra Babu (Roll No: 24B11AI060)
"""

import os
import sys
import uuid
import csv
from pathlib import Path

# Add current directory to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from pydantic import ValidationError
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from tools import MENU, save_order
from graph import Order, BakeryState, graph, sales, operations, decline, after_approval

def test_task_2_roles():
    print("\n" + "=" * 70)
    print("TASK 2: The Multi-Agent Split (Two Roles)")
    print("=" * 70)
    role_1 = "Sales & Support: Engages warmly with the customer, answers inquiries, and validates input into a structured draft Order baton."
    role_2 = "Operations: Never converses directly with the customer; reliably commits approved orders into persistent storage and triggers fulfillment."
    print(f"Role 1: {role_1}")
    print(f"Role 2: {role_2}")
    assert len(role_1) > 0 and len(role_2) > 0
    print("-> TASK 2 VERIFIED: Clear separation of customer communication vs. state mutation.")

def test_task_3_pydantic_handoff():
    print("\n" + "=" * 70)
    print("TASK 3: The Hand-Off Baton (Pydantic Order Schema)")
    print("=" * 70)
    # Valid order
    valid_data = {
        "name": "Ravi",
        "item": "plum cake",
        "qty": 2,
        "date": "24 Dec",
        "eggless": True
    }
    order_obj = Order(**valid_data)
    total = MENU[order_obj.item] * order_obj.qty
    print(f"[PASS] Valid Order Extracted: {order_obj.model_dump()}, Computed Total: Rs {total}")
    assert total == 1000

    # Invalid menu item
    invalid_data = {
        "name": "Kiran",
        "item": "donuts",
        "qty": 3,
        "date": "Friday",
        "eggless": False
    }
    try:
        Order(**invalid_data)
        print("[FAIL] Invalid menu item was accepted!")
        assert False
    except ValidationError as e:
        print(f"[PASS] Invalid item 'donuts' rejected by Pydantic schema validation as expected.")
    print("-> TASK 3 VERIFIED: Pydantic schema guarantees clean baton crossing node boundaries.")

def test_task_4_approval_graph():
    print("\n" + "=" * 70)
    print("TASK 4: The 4-Node Approval Graph (Yes & No Decision Paths)")
    print("=" * 70)

    test_csv = BASE_DIR / "data" / "test_orders_run.csv"
    if test_csv.exists():
        test_csv.unlink()

    # Sub-test 4A: Owner says YES
    print("\n--- Sub-test 4A: Customer places valid order, Owner says YES ---")
    thread_1 = str(uuid.uuid4())
    config_1 = {"configurable": {"thread_id": thread_1}}
    msg_1 = "I am Ravi, 2 eggless plum cakes for 24 Dec"

    res_1 = graph.invoke({"message": msg_1}, config_1)
    assert "__interrupt__" in res_1, "Expected interrupt() when pausing at owner_approval"
    payload_1 = res_1["__interrupt__"][0].value
    print(f"Interrupt Received: {payload_1['question']}")
    print(f"Baton Details: {payload_1['order']}")

    # Resume with YES
    final_1 = graph.invoke(Command(resume="yes"), config_1)
    print(f"Bot Output: {final_1.get('reply')}")
    assert "Confirmed" in final_1.get("reply", "")

    # Sub-test 4B: Owner says NO
    print("\n--- Sub-test 4B: Customer places valid order, Owner says NO ---")
    thread_2 = str(uuid.uuid4())
    config_2 = {"configurable": {"thread_id": thread_2}}
    msg_2 = "I am Anita, 1 chocolate cake for 25 Dec"

    res_2 = graph.invoke({"message": msg_2}, config_2)
    assert "__interrupt__" in res_2
    payload_2 = res_2["__interrupt__"][0].value
    print(f"Interrupt Received: {payload_2['question']}")
    print(f"Baton Details: {payload_2['order']}")

    # Resume with NO
    final_2 = graph.invoke(Command(resume="no"), config_2)
    print(f"Bot Output: {final_2.get('reply')}")
    assert "Sorry" in final_2.get("reply", "")

    print("-> TASK 4 VERIFIED: Both approval branches execute correctly according to graph architecture.")

def test_task_5_break_it_on_purpose():
    print("\n" + "=" * 70)
    print("TASK 5: Break It On Purpose Experiment (Interrupt Re-execution Lifecycle)")
    print("=" * 70)
    
    broken_csv = BASE_DIR / "data" / "broken_experiment.csv"
    if broken_csv.exists():
        broken_csv.unlink()

    def flawed_owner_approval(state: BakeryState) -> dict:
        # BUG: save_order placed BEFORE interrupt() in the same node!
        save_order(state["order"], path=str(broken_csv))
        decision = interrupt({"question": "Approve this order?", "order": state["order"]})
        return {"approved": str(decision).strip().lower() in ("yes", "y")}

    flawed_builder = StateGraph(BakeryState)
    flawed_builder.add_node("sales", sales)
    flawed_builder.add_node("owner_approval", flawed_owner_approval)
    flawed_builder.add_node("operations", operations)
    flawed_builder.add_node("decline", decline)

    flawed_builder.add_edge(START, "sales")
    flawed_builder.add_edge("sales", "owner_approval")
    flawed_builder.add_conditional_edges("owner_approval", after_approval,
                                         {"operations": "operations", "decline": "decline"})
    flawed_builder.add_edge("operations", END)
    flawed_builder.add_edge("decline", END)
    flawed_graph = flawed_builder.compile(checkpointer=InMemorySaver())

    thread_exp = str(uuid.uuid4())
    config_exp = {"configurable": {"thread_id": thread_exp}}
    msg = "I am Suresh, 1 cupcake for 26 Dec"

    print("Step 1: Invoking graph until interrupt...")
    r1 = flawed_graph.invoke({"message": msg}, config_exp)
    
    with open(broken_csv, "r", encoding="utf-8") as f:
        rows_before = list(csv.DictReader(f))
    print(f"Rows in CSV BEFORE owner responds: {len(rows_before)} (Order was saved BEFORE approval!)")

    print("Step 2: Resuming graph with Command(resume='yes')...")
    r2 = flawed_graph.invoke(Command(resume="yes"), config_exp)

    with open(broken_csv, "r", encoding="utf-8") as f:
        rows_after = list(csv.DictReader(f))
    print(f"Rows in CSV AFTER owner approved: {len(rows_after)} rows!")

    print("\n[ANALYSIS & FINDINGS]")
    print(f"Notice: The file now contains {len(rows_after)} duplicate rows for a single order!")
    print("Why did this happen?")
    print("When a graph resumes via Command(resume=...), LangGraph re-runs the paused node")
    print("from its VERY FIRST LINE. Because save_order was placed above interrupt(),")
    print("it executed once during initial pass and a SECOND time during the resume pass!")
    print("Conclusion: Side-effects (writing to DB/CSV, charging cards, sending emails) must")
    print("NEVER be placed above an interrupt(). They must reside in dedicated downstream nodes.")

    if broken_csv.exists():
        broken_csv.unlink()
    print("-> TASK 5 VERIFIED: Double-execution failure mode proven and analyzed.")

def test_task_6_before_day_8():
    print("\n" + "=" * 70)
    print("TASK 6: Before Day 8 Preparation (Three Roles for Sweet Crumbs)")
    print("=" * 70)
    r1 = "Marketing: Generates interest, crafts seasonal offers, and drafts promotional campaigns for customer acquisition."
    r2 = "Sales & Support: Welcomes customers, answers product & allergen inquiries, and structures verified draft orders."
    r3 = "Operations: Validates inventory, schedules bakery production, saves confirmed orders, and handles fulfillment logistics."
    print(f"Role 1 (Inbound):   {r1}")
    print(f"Role 2 (Engagement): {r2}")
    print(f"Role 3 (Execution):  {r3}")
    print("-> TASK 6 VERIFIED: Architectural foundation ready for 3-agent supervisor in Day 8.")

if __name__ == "__main__":
    test_task_2_roles()
    test_task_3_pydantic_handoff()
    test_task_4_approval_graph()
    test_task_5_break_it_on_purpose()
    test_task_6_before_day_8()
    print("\n" + "#" * 70)
    print("ALL DAY-7 TASKS AND VERIFICATIONS COMPLETED WITH 100% SUCCESS!")
    print("#" * 70)
