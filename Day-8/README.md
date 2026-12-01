# Day-8: An AI Workforce with a Supervisor 🌿🤖

**Course:** AI Agents Workshop (Level 3: Multi-Agent Systems)  
**Session:** Day 8 (Session 3 of 3) · Offline Lab  
**Student:** Manindra Babu  
**Roll Number:** `24B11AI060`  
**Custom Business Project:** **GreenLeaf Urban Plant & Terrarium Studio** *(Unique Student Idea)*  
**Model Provider:** Groq (`openai/gpt-oss-120b`) / Google Gemini (`gemini-2.5-flash`) via LangGraph  
**Frameworks:** LangGraph (`StateGraph`, `START`, `END`, `interrupt`, `Command`, `GraphRecursionError`), ChromaDB, Pydantic  

---

## 📌 Executive Summary
**Day 8 completes Level 3 (Multi-Agent Systems)** by scaling from a two-node approval flow into a full **Supervisor-Managed AI Workforce** designed from the ground up for **GreenLeaf Urban Plant & Terrarium Studio**:
1. **Role Cards:** Distinct, non-overlapping responsibilities for **Marketing**, **Sales & Support**, and **Operations**.
2. **Shared-State Contract (`TeamState`):** Strict one-writer-per-key governance across 8 typed state fields.
3. **Modular Project Architecture:** Clean separation of concerns across `tools.py` $\rightarrow$ `agents.py` $\rightarrow$ `team.py` $\rightarrow$ `app.py`.
4. **Hybrid Supervisor Decision Engine:** Deterministic Python code rules first (instant, zero-token, 100% reliable), LLM structured routing (`Literal["marketing", "sales", "operations", "FINISH"]`) second.
5. **Owner Approval & Safety Fuse:** Mandatory `owner_approval` gate before `operations` persists orders, `recursion_limit` catching `GraphRecursionError`, and full audit logging in `team.log` (git-ignored).

---

## 🃏 Task 1: Role Cards (GreenLeaf Studio)

| Role Card | Marketing | Sales & Support | Operations |
| :--- | :--- | :--- | :--- |
| **Job** | Draft Instagram posts & seasonal workshop promos | Answer plant care/delivery/catalog queries & collect orders | Save approved orders to CSV & issue studio invoices |
| **Tools** | None (writing only) | `get_price`, `is_open`, `search_faq` | `save_order` |
| **Reads** | `message` | `message` | `order` |
| **Writes** | `post`, `reply`, `done` | `reply`, `order`, `done` | `invoice`, `reply`, `done` |
| **Needs Approval?** | Yes, before publishing | Only for bulk discounts (10+ units) | Yes, always via `owner_approval` |
| **Never** | Invent prices or unauthorized offers | Promise unverified delivery times or save orders directly | Chat with customers except returning final confirmation invoice |

---

## 📜 Task 2: The Shared-State Contract (`TeamState`)

```python
class TeamState(TypedDict, total=False):
    message: str      # written by: app               read by: supervisor, sales, marketing
    reply: str        # written by: each agent        read by: app (returned to user)
    order: dict       # written by: sales ONLY        read by: owner_approval, operations
    approved: bool    # written by: owner_approval    read by: supervisor, after_approval
    invoice: str      # written by: operations ONLY   read by: app
    post: str         # written by: marketing ONLY    read by: owner
    done: list        # written by: each agent        read by: supervisor
    next: str         # written by: supervisor ONLY   read by: routing edge
```

---

## 🏗️ Task 3: Supervisor Hub-and-Spoke Architecture

```
                         +---------+
                         |  START  |
                         +----+----+
                              |
                              v
                       +--------------+
         +-----------> |  supervisor  | <-----------+
         |             +------+-------+             |
         |                    |                     |
         |         [route: state["next"]]           |
         |        /           |           \         |
         | "mkt" /     "sales"|     "ops"  \        |
         |      v             v             v       |
   +-----------+       +-----------+   +----------------+
   | marketing |       |   sales   |   | owner_approval | (interrupt)
   +-----+-----+       +-----+-----+   +-------+--------+
         |                   |                 |
         |                   |         [after_approval]
         |                   |          /            \
         |                   |   "yes" /              \ "no"
         |                   |        v                v
         |                   | +------------+    +----------+
         |                   | | operations |    | decline  |
         |                   | +-----+------+    +----+-----+
         |                   |       |                |
         +-------------------+-------+----------------+
                              |
                         ["FINISH"] -> END
```

---

## 💥 Task 4: "Break It on Purpose" Experiment
- **Experiment:** Removed deterministic code rules (`if "approved" in state: FINISH`, etc.) from `supervisor` and enforced a tight `recursion_limit` (`6` in `task.py`, `4` in `task.ipynb`).
- **Findings:**
  - Without code rules, every single turn (even after `operations` or `sales` finishes) forces an extra LLM structured-output call.
  - Under a tight `recursion_limit`, LangGraph raises `GraphRecursionError`, which `app.py` catches to return a graceful fallback message (*"Sorry, that took longer than expected. The owner will reply personally."*).
  - Keeping deterministic code rules first eliminates unnecessary LLM calls and prevents runaway loops.

---

## 🧪 Task 5: Multi-Agent Sign-Off Verification Results

All tests executed cleanly in both [`Day-8/task.py`](file:///c:/Users/manin/OneDrive/Desktop/Projects/Agentic%20AI/Day-8/task.py) and [`Day-8/task.ipynb`](file:///c:/Users/manin/OneDrive/Desktop/Projects/Agentic%20AI/Day-8/task.ipynb):

| Test ID | Scenario | Route / Behavior | Outcome | Result |
| :---: | :--- | :--- | :--- | :---: |
| **DAY8-01** | Role Cards & `TeamState` Contract | Verified all 3 role cards & 8 state keys | Exact contract match | **PASS [OK]** |
| **DAY8-02** | Customer FAQ (*"Do you deliver and are your terrariums pet-safe?"*) | `supervisor` $\rightarrow$ `sales` $\rightarrow$ `FINISH` | Answered via `search_faq`; no interrupt triggered | **PASS [OK]** |
| **DAY8-03** | Order + Owner Approves (`yes`) (*"Aarav, 2 moss terrariums with gift wrap for Saturday"*) | `sales` $\rightarrow$ `owner_approval` (`yes`) $\rightarrow$ `operations` $\rightarrow$ `FINISH` | CSV incremented (`+1` row), Rs 1,700 invoice issued | **PASS [OK]** |
| **DAY8-04** | Order + Owner Declines (`no`) (*"Meera, 1 bonsai starter for Sunday"*) | `sales` $\rightarrow$ `owner_approval` (`no`) $\rightarrow$ `decline` $\rightarrow$ `FINISH` | Polite decline returned; CSV unchanged | **PASS [OK]** |
| **DAY8-05** | Owner Marketing (*"Owner: write a weekend Instagram post..."*) | `supervisor` $\rightarrow$ `marketing` $\rightarrow$ `FINISH` | Draft Instagram post returned; nothing published | **PASS [OK]** |
| **DAY8-06** | Break It on Purpose + `team.log` Audit | No code rules + tight `recursion_limit` | Safety fuse & `team.log` audit verified | **PASS [OK]** |

- **Git Hygiene Verified:** `.env`, `team.log`, and `data/chroma/` are excluded via `.gitignore`.
