# Day-7: VS Code, Hand-offs and Owner Approval 🏪🛑

**Course:** AI Agents Workshop (Level 3: Multi-Agent Systems)  
**Session:** Day 7 (Session 2 of 3) · Offline Lab  
**Student:** Manindra Babu  
**Roll Number:** `24B11AI060`  
**Case Study:** Sweet Crumbs Home Bakery & Cafe  
**Model Provider:** Groq (`openai/gpt-oss-120b`) / Google Gemini (`gemini-2.5-flash`) via LangGraph  
**Frameworks:** LangGraph (`StateGraph`, `START`, `END`, `interrupt`, `Command`), Pydantic (`BaseModel`, `Field`, `Literal`)  
**Storage:** Persistent CSV storage (`data/orders.csv`) & In-Memory Checkpointing (`InMemorySaver`)

---

## 📌 Executive Summary
**Day 7 marks the transition from single-notebook exploratory prototypes to a production-grade multi-agent modular architecture in VS Code.**  
Up through Day 6, agents ran in single unconstrained loops or simple linear routers. In **Day 7**, we introduce human governance and structured state delegation:
1. **From Colab to VS Code:** Moving code into clean, modular `.py` files (`tools.py`, `graph.py`, `app.py`) with private virtual environments and zero-leak `.gitignore` protections.
2. **When to Split an Agent:** Dividing Sweet Crumbs into two specialized roles: **Sales & Support** (customer-facing) and **Operations** (record-keeping and fulfillment).
3. **Hand-Off Through the State:** Using a strictly typed Pydantic `Order` model as a clean relay baton passed between nodes in `BakeryState`.
4. **Human-in-the-Loop Governance:** Enforcing the core business rule: *"Nothing is saved or confirmed until the owner explicitly approves."* Built directly into the graph geometry using `interrupt()` and `Command(resume=...)`.
5. **Interactive Jupyter Notebook (`task.ipynb`) & Script (`task.py`):** Fully implemented, executed, and validated with live outputs and 100% test passing scores.

---

## 🏗️ Architecture: The 4-Node Approval Graph

```
                              +---------+
                              |  START  |
                              +----+----+
                                   |
                                   v
                             +-----------+
                             |   sales   | (Extracts & checks draft Order)
                             +-----+-----+
                                   |
                                   v
                           +---------------+
                           | owner_approval| (Calls interrupt(...) & pauses)
                           +-------+-------+
                                   |
                           [after_approval]
                            /             \
                    "yes"  /               \  "no"
                          v                 v
                   +------------+    +------------+
                   | operations |    |  decline   |
                   | (save order|    | (polite    |
                   | + confirm) |    |  response) |
                   +-----+------+    +-----+------+
                         \                 /
                          \               /
                           v             v
                              +-------+
                              |  END  |
                              +-------+
```

### Core Design Principle: Safety in Graph Geometry
Rather than relying on a loose system prompt instruction that the LLM might hallucinate or bypass, **the only pathway to the `operations` node physically passes through the `owner_approval` checkpoint**. It is structurally impossible for an unapproved order to reach the persistence layer.

---

## 🛠️ The Student 50% "Do It Yourself" Implementation

### Task 1: Project, Virtual Environment & Secrets Setup
- Organized the project into modular components:
  - `tools.py`: LLM client configuration, menu catalog, and `save_order` file append logic.
  - `graph.py`: State definition, Pydantic schemas, graph nodes, and conditional edges.
  - `app.py`: Interactive CLI loop handling human-in-the-loop terminal prompts.
- Configured `.gitignore` to prevent any leakage of `.env`, `.venv/`, credentials, or temporary artifacts.

### Task 2: Multi-Agent Split (Two Roles)
- **Role 1 (Sales & Support):**  
  *"Engages warmly with the customer, answers inquiries, and validates input into a structured draft Order baton."*
- **Role 2 (Operations):**  
  *"Never converses directly with the customer; reliably commits approved orders into persistent storage and triggers fulfillment."*

### Task 3: The Hand-Off Baton (Pydantic Schema)
To ensure zero data corruption during the relay hand-off:
```python
class Order(BaseModel):
    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="Quantity ordered", ge=1)
    date: str = Field(description="Pickup date as stated by customer")
    eggless: bool = Field(description="True if customer asked for eggless")
```
- **Validation Guarantee:** Out-of-menu items (e.g., *"3 donuts for Friday"*) or invalid quantities are immediately rejected by Pydantic before reaching the owner or storage.

### Task 4: The 4-Node Approval Graph Execution
- **State Definition:**
  ```python
  class BakeryState(TypedDict, total=False):
      message: str      # Customer message
      order: dict       # Extracted Order baton
      approved: bool    # Owner decision flag
      reply: str        # Bot response
  ```
- **Execution Lifecycle:**
  1. Customer submits: `"I am Ravi, 2 eggless plum cakes for 24 Dec"`.
  2. `sales` node extracts `order = {"name": "Ravi", "item": "plum cake", "qty": 2, "date": "24 Dec", "eggless": True, "total": 1000}`.
  3. `owner_approval` triggers `interrupt({"question": "Approve this order?", "order": state["order"]})`. The graph pauses and saves state under `thread_id`.
  4. Terminal prompts owner: `Approve? (yes / no)`.
  5. If **YES**: Resumed via `Command(resume="yes")` $\rightarrow$ routes to `operations` $\rightarrow$ appends row to `data/orders.csv` $\rightarrow$ replies with confirmation.
  6. If **NO**: Resumed via `Command(resume="no")` $\rightarrow$ routes to `decline` $\rightarrow$ 0 rows appended $\rightarrow$ replies with polite cancellation.

### Task 5: "Break It On Purpose" Experiment
We intentionally relocated `save_order()` **above** `interrupt()` inside the `owner_approval` node to observe failure behavior:
```python
# FLAWED NODE:
def flawed_owner_approval(state: BakeryState) -> dict:
    save_order(state["order"], path="data/broken.csv")  # BUG!
    decision = interrupt(...)
    return {"approved": decision == "yes"}
```
- **Observed Behavior:**
  - Before owner input: `1 row` was already written to CSV (order recorded before approval!).
  - After owner approved (`Command(resume="yes")`): `2 rows` were present in CSV!
- **Root Cause & Architectural Rule:**
  When a paused graph resumes, LangGraph **re-executes the interrupted node from its very first line**. Any non-idempotent side effects (DB writes, email dispatches, card charges) placed before `interrupt()` run twice.  
  > **Golden Rule:** Side-effects must **never** precede an `interrupt()`. They belong in dedicated downstream nodes (`operations`).

### Task 6: Before Day 8 Preparation (Three Roles for Sweet Crumbs)
Preparing for the 3-agent supervisor architecture in Day 8:
1. **Marketing Agent (Inbound):** Generates brand awareness, crafts festival offers, and drafts promotional campaigns for customer acquisition.
2. **Sales & Support Agent (Engagement):** Welcomes customers, answers product & allergen inquiries, and structures verified draft orders.
3. **Operations Agent (Fulfillment):** Validates inventory, schedules bakery production, saves confirmed orders, and handles fulfillment logistics.

---

## 🧪 Automated Verification Suite Results

| Test ID | Task / Target | Input Scenario | Expected Outcome | Actual Output | Result |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **DAY7-01** | Task 2 · Roles | Agent Split Definitions | 2 distinct roles | Sales & Support vs Operations separation | **PASS [OK]** |
| **DAY7-02** | Task 3 · Valid Baton | "Ravi, 2 eggless plum cakes for 24 Dec" | Order validated, Total = 1000 | `Order(name='Ravi', item='plum cake', qty=2, date='24 Dec', eggless=True)` | **PASS [OK]** |
| **DAY7-03** | Task 3 · Schema Check | "Kiran, 3 donuts for Friday" | ValidationError (`donuts` invalid) | Rejected before graph execution | **PASS [OK]** |
| **DAY7-04** | Task 4 · YES Branch | Order approved by owner (`yes`) | Row added to CSV, Confirmed reply | `Confirmed, Ravi! 2 x plum cake for 24 Dec, Rs 1000.` | **PASS [OK]** |
| **DAY7-05** | Task 4 · NO Branch | Order declined by owner (`no`) | 0 rows added, Decline reply | `Sorry, we can't confirm this order right now...` | **PASS [OK]** |
| **DAY7-06** | Task 5 · Break Experiment | Side-effect before interrupt | Duplicate write detected & explained | 2 rows written; re-execution lifecycle verified | **PASS [OK]** |
| **DAY7-07** | Task 6 · Day 8 Prep | 3 Agent Roles defined | Marketing, Sales, Operations | Clear responsibilities documented | **PASS [OK]** |

### 📈 Final Score:
- **Total Tests:** 7
- **Passed:** 7 (100%)
- **Failed:** 0
