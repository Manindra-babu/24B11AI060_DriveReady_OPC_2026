"""
Day-8 Automated Verification & Student 50% "Do It Yourself" Suite
Course: AI Agents Workshop (Level 3: Multi-Agent Systems)
Session: Day 8 (Session 3 of 3) - An AI Workforce with a Supervisor
Student: Manindra Babu (Roll No: 24B11AI060)
Custom Business Idea: GreenLeaf Urban Plant & Terrarium Studio
"""

import csv
import json
import logging
import os
import sys
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

LOG_PATH = BASE_DIR / "team.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
)

from langgraph.types import Command
from langgraph.errors import GraphRecursionError
from tools import CATALOG, llm
from team import TeamState, Decision, SUPERVISOR_PROMPT, graph, build_team_graph


def test_1_role_cards_and_contract():
    print("\n" + "=" * 72)
    print("TASK 1 & 2: Role Cards & Shared-State Contract (GreenLeaf Studio)")
    print("=" * 72)
    role_cards = {
        "Marketing": {
            "Job": "Draft social media posts and seasonal plant offers for the studio owner",
            "Tools": "None (drafting only)",
            "Reads": "message",
            "Writes": "post, reply, done",
            "Needs Approval": "Yes, before publishing",
            "Never": "Invent prices or unauthorized discounts",
        },
        "Sales & Support": {
            "Job": "Answer plant care/delivery/catalog queries and collect complete orders",
            "Tools": "get_price, is_open, search_faq",
            "Reads": "message",
            "Writes": "reply, order, done",
            "Needs Approval": "Only for bulk corporate discounts (10+ units)",
            "Never": "Promise unverified delivery times or save orders directly",
        },
        "Operations": {
            "Job": "Save owner-approved orders to CSV and generate studio invoices",
            "Tools": "save_order",
            "Reads": "order",
            "Writes": "invoice, reply, done",
            "Needs Approval": "Yes, routed strictly through owner_approval interrupt",
            "Never": "Chat with customers except returning final confirmation invoice",
        },
    }
    for role, card in role_cards.items():
        print(f"  [{role}] Job: {card['Job']} | Writes: {card['Writes']}")

    expected_keys = {"message", "reply", "order", "approved", "invoice", "post", "done", "next"}
    actual_keys = set(TeamState.__annotations__.keys())
    assert expected_keys == actual_keys, f"Contract mismatch: {actual_keys}"
    print(f"  [PASS] TeamState contract verified with all 8 keys: {sorted(actual_keys)}")


def test_2_signoff_faq_no_approval():
    print("\n" + "=" * 72)
    print("SIGN-OFF TEST 1: Customer FAQ Inquiry (No Owner Approval Needed)")
    print("=" * 72)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke(
        {"message": "Do you deliver and are your terrariums pet-safe?", "done": []}, cfg
    )
    assert "__interrupt__" not in res, "FAQ should not trigger owner approval!"
    print("  Bot:", res["reply"])
    assert len(res["reply"]) > 10
    print("  [PASS] Sales answered FAQ directly and supervisor finished without interrupt.")


def test_3_signoff_order_yes():
    print("\n" + "=" * 72)
    print("SIGN-OFF TEST 2: Order Placed -> Owner Approves (YES) -> Invoice + CSV")
    print("=" * 72)
    orders_csv = BASE_DIR / "data" / "orders.csv"
    before_count = 0
    if orders_csv.exists():
        with open(orders_csv, "r", encoding="utf-8") as f:
            before_count = len(list(csv.DictReader(f)))

    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res1 = graph.invoke(
        {"message": "Hi, I am Aarav, 2 moss terrariums with gift wrap for Saturday", "done": []},
        cfg,
    )
    assert "__interrupt__" in res1, "Order must pause at owner_approval!"
    o = res1["__interrupt__"][0].value["order"]
    print(f"  [INTERRUPT] Owner Approval Prompt: {o}")
    assert o["item"] == "moss terrarium" and o["qty"] == 2 and o["total"] == 1700

    res2 = graph.invoke(Command(resume="yes"), cfg)
    print("  Bot:\n" + res2["reply"])
    assert "INVOICE" in res2["reply"] and "1700" in res2["reply"]

    with open(orders_csv, "r", encoding="utf-8") as f:
        after_count = len(list(csv.DictReader(f)))
    assert after_count == before_count + 1, "Expected 1 new row in data/orders.csv"
    print(f"  [PASS] Approved order persisted ({before_count} -> {after_count} rows) and invoiced.")


def test_4_signoff_order_no():
    print("\n" + "=" * 72)
    print("SIGN-OFF TEST 3: Order Placed -> Owner Declines (NO) -> CSV Unchanged")
    print("=" * 72)
    orders_csv = BASE_DIR / "data" / "orders.csv"
    with open(orders_csv, "r", encoding="utf-8") as f:
        before_count = len(list(csv.DictReader(f)))

    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res1 = graph.invoke(
        {"message": "I am Meera, 1 bonsai starter for Sunday", "done": []}, cfg
    )
    assert "__interrupt__" in res1
    res2 = graph.invoke(Command(resume="no"), cfg)
    print("  Bot:", res2["reply"])
    assert "Sorry" in res2["reply"]

    with open(orders_csv, "r", encoding="utf-8") as f:
        after_count = len(list(csv.DictReader(f)))
    assert after_count == before_count, "Declined order must NOT write to orders.csv!"
    print(f"  [PASS] Declined order blocked cleanly; CSV row count unchanged ({after_count}).")


def test_5_signoff_marketing():
    print("\n" + "=" * 72)
    print("SIGN-OFF TEST 4: Owner Request -> Marketing Drafts Post")
    print("=" * 72)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke(
        {"message": "Owner: write a weekend Instagram post for our moss terrariums and Saturday workshop", "done": []},
        cfg,
    )
    assert "__interrupt__" not in res
    print("  Bot:\n" + res["reply"])
    assert "post" in res and len(res["post"]) > 10
    print("  [PASS] Marketing drafted post and returned cleanly.")


def test_6_break_it_on_purpose_recursion_limit():
    print("\n" + "=" * 72)
    print("TASK 4: Break It On Purpose (No Code Rules + recursion_limit=6)")
    print("=" * 72)
    decider = llm.with_structured_output(Decision)
    log = logging.getLogger("team")

    def no_rules_supervisor(state: TeamState) -> dict:
        # FLAW: Removed deterministic code rules! Relies purely on LLM even after completion.
        summary = {
            "message": state["message"],
            "done": state.get("done", []),
            "has_order": "order" in state,
        }
        d = decider.invoke([("system", SUPERVISOR_PROMPT), ("human", json.dumps(summary))])
        log.info("no_rules_supervisor -> %s (%s)", d.next, d.reason)
        return {"next": d.next}

    flawed_graph = build_team_graph(supervisor_fn=no_rules_supervisor)
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 6}

    hit_recursion = False
    try:
        res = flawed_graph.invoke(
            {"message": "I am Kiran, 1 succulent bowl for Friday", "done": []}, cfg
        )
        if "__interrupt__" in res:
            res = flawed_graph.invoke(Command(resume="yes"), cfg)
        print("  Flawed graph finished unexpectedly without hitting limit=6; reply:", res.get("reply"))
    except GraphRecursionError:
        hit_recursion = True
        print("  [EXPECTED FAILURE] GraphRecursionError caught at recursion_limit=6!")
        print("  Analysis: Without deterministic code rules ('if approved in state: FINISH'),")
        print("  every step requires an LLM routing call and can easily exceed a tight limit=6")
        print("  or bounce repeatedly between agents, burning tokens until the fuse blows.")

    # Verify team.log recorded the trace
    assert LOG_PATH.exists() and LOG_PATH.stat().st_size > 0
    print(f"  [PASS] team.log populated ({LOG_PATH.stat().st_size} bytes). Recursion test status: hit_limit={hit_recursion}")


if __name__ == "__main__":
    test_1_role_cards_and_contract()
    test_2_signoff_faq_no_approval()
    test_3_signoff_order_yes()
    test_4_signoff_order_no()
    test_5_signoff_marketing()
    test_6_break_it_on_purpose_recursion_limit()
    print("\n" + "#" * 72)
    print("ALL DAY-8 TASKS & SIGN-OFF TESTS COMPLETED WITH 100% SUCCESS!")
    print("#" * 72)
