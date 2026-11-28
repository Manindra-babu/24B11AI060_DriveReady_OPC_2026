# Day-6: Workflows, Planning, and LangGraph 🚂🔀

**Course:** AI Agents Workshop (Level 3: Multi-Agent Systems)  
**Session:** Day 6 (Session 1 of 3)  
**Student:** Manindra Babu  
**Roll Number:** `24B11AI060`  
**Case Study:** Sweet Crumbs Home Bakery & Cafe  
**Model Provider:** Groq (`openai/gpt-oss-120b`) / Google Gemini (`gemini-3.5-flash`) via LangGraph  
**Frameworks:** LangGraph (`StateGraph`, `START`, `END`, `ToolNode`, `tools_condition`) & LangChain  
**Tools Integrated:** Bakery Tools (`get_price`, `is_open`, `search_faq`, `log_order`) + Wikipedia Research Tool (`WikipediaQueryRun` — zero API key required)

---

## 📌 Executive Summary
**Day 6 marks the beginning of Level 3 (Multi-Agent Systems).**  
Up through Day 5, a single agent handled everything in an unconstrained ReAct loop. In **Day 6**, we introduce **Workflows and LangGraph**:
- **Workflows vs. Agents:** A workflow fixes the path in code (like a train on tracks), whereas an agent dynamically chooses its actions at runtime (like an auto-rickshaw navigating traffic). Real production systems combine both: a **predictable workflow on the outside** with **specialized agents on the inside**.
- **Planning Techniques:** Understanding Chain-of-Thought (CoT), ReAct (Think-Act-Observe-Repeat), and Plan-and-Execute architectures.
- **Two Complete Systems Built in `task.ipynb` (and `task.py`):**
  1. **Cyclic Tool-Calling Graph:** Built using LangGraph prebuilt primitives (`ToolNode` and `tools_condition`), integrating a free public Wikipedia research tool and bakery tools.
  2. **Hierarchical Multi-Agent Router Workflow:** A structured workflow that classifies user intent via Pydantic (`Literal["order", "faq", "other"]`) and conditionally routes requests to dedicated, specialized sub-agents (`faq_agent` vs. `order_agent`).
- **Interactive Jupyter Notebook (`task.ipynb`):** Complete, runnable notebook with executed cell outputs, rich step-by-step markdown explanations, Mermaid-styled state diagrams, and streaming traces.
- **Real-Time Streaming:** Demonstrating `stream_mode="updates"` to inspect the execution trajectory and intent classification step-by-step.

---

## 🏗️ Architecture & Core Concepts Covered

### 1. The Train and the Auto-Rickshaw Mental Model
```
+----------------------------------------------------------------------------------------+
|                                WORKFLOW VS. AGENT                                      |
+------------------------------------+---------------------------------------------------+
| Feature                            | Workflow (The Train)    | Agent (The Auto-Rickshaw)|
+------------------------------------+-------------------------+-------------------------+
| Path Determinism                   | Fixed in code           | Chosen at runtime by LLM|
| Predictability                     | High (known sequence)   | Flexible (dynamic loop) |
| Best For                           | Business procedures     | Open-ended reasoning    |
| Sweet Crumbs Role                  | Reception & routing     | Focused task execution  |
+------------------------------------+-------------------------+-------------------------+
```
> **Core Architectural Pattern:** *Workflow on the outside, focused agents on the inside.*

### 2. Planning Techniques Comparison
1. **Chain-of-Thought (CoT):** Step-by-step reasoning in a single prompt without external tools. Suitable for math/logic with internal knowledge.
2. **ReAct:** Think $\rightarrow$ Act (call tool) $\rightarrow$ Observe (read result) $\rightarrow$ Repeat. Facts come from external tools.
3. **Plan-and-Execute:** The agent writes a complete numbered action plan first, executes each step sequentially, and checks off items.

---

## 🛠️ System 1: Cyclic Tool-Calling Graph (`ToolNode` & `tools_condition`)

Derived from the workshop's tool-calling notebook (`Copy_of_Langgraph_Chatbot_With_Tools.ipynb`):

```
         +---------+
         |  START  |
         +----+----+
              |
              v
       +--------------+
  +--> |   chatbot    | <---+
  |    +------+-------+     |
  |           |             |
  |    (tools_condition)    |
  |       /        \        |
  |  [tool calls]  [no tools]
  |     /            \      |
  |    v              v     |
  | +-------+      +-----+  |
  | | tools |      | END |  |
  | +---+---+      +-----+  |
  |     |                   |
  +-----+-------------------+
```

### Components:
- **State Definition:**
  ```python
  class ChatbotState(TypedDict):
      messages: Annotated[List[BaseMessage], add_messages]
  ```
- **Integrated Tools:**
  - `wiki_tool`: Wikipedia research via `WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())`. **Requires zero API keys!**
  - `get_price`: Exact unit pricing arithmetic.
  - `is_open`: Dynamic opening hours.
  - `search_faq`: Policy retrieval.
- **Dynamic Routing:** `tools_condition` automatically checks whether the LLM produced `tool_calls`. If yes, it routes to `ToolNode`; if not, it transitions to `END`.

---

## 🔀 System 2: Hierarchical Multi-Agent Router Workflow

Derived from the Day 6 tutorial curriculum and `agenticAI_Day1_6.ipynb`:

```
                             +---------+
                             |  START  |
                             +----+----+
                                  |
                                  v
                           +--------------+
                           |   classify   |
                           +------+-------+
                                  |
                        [route_decision]
                        /        |        \
                "order"/   "faq" |         \"other"
                      v          v          v
                 +-------+   +-------+   +-------+
                 | order |   |  faq  |   | other |
                 +---+---+   +---+---+   +---+---+
                     \           |           /
                      \          |          /
                       v         v         v
                             +-------+
                             |  END  |
                             +-------+
```

### 1. State & Intent Schema
```python
class BakeryWorkflowState(TypedDict):
    message: str     # User prompt
    intent: str      # Classified by classify_node
    reply: str       # Produced by target sub-agent

class IntentClassifier(BaseModel):
    intent: Literal["order", "faq", "other"]
```

### 2. Specialized Sub-Agents:
- **`faq_agent`:** Given *only* `[search_faq, get_price, is_open]`. Lacks `log_order` so it is physically impossible for it to accidentally log an order while answering inquiries.
- **`order_agent`:** Given *only* `[get_price, log_order]`. Focused entirely on validating order quantities, names, dates, and recording bookings.
- **`other` Node:** Fast, zero-token static response for greetings and non-bakery chit-chat.

### 3. Step-by-Step State Evolution
The shared state dictionary acts as a **job card** traveling through the graph:
1. `{"message": "Do you deliver to my area?"}`
2. `classify` updates: `{"intent": "faq"}`
3. `route_decision` routes to `faq` node.
4. `faq` sub-agent updates: `{"reply": "We deliver to locations within 5 km..."}`
5. Graph exits at `END`.

---

## 🧪 Automated Verification & Regression Suite

All test scenarios execute automatically in `python Day-6/task.py`:

| Test ID | System / Category | Input Query | Expected Intent / Route | Actual Bot Output | Result |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **CYCLIC-01** | ToolNode Graph · Wikipedia | *"Who is Alan Turing? Summarize in 1 sentence."* | Dynamic Tool Call | "Alan Turing was a pioneering British mathematician and computer scientist who laid the foundations of modern computing..." | **PASS [OK]** |
| **CYCLIC-02** | ToolNode Graph · Bakery Tools | *"What are your opening hours on Sunday and how much are 3 cupcakes?"* | Multi-Tool Coordination | "Our bakery is open on Sunday from 10 am to 6 pm. Three cupcakes cost ₹ 240." | **PASS [OK]** |
| **ROUTER-01** | Multi-Agent Router · FAQ | *"Do you deliver to my area and what is the delivery charge?"* | `faq` | "We deliver to locations within 5 km of the bakery. The delivery charge is Rs 50, and it’s free for orders over Rs 1,000..." | **PASS [OK]** |
| **ROUTER-02** | Multi-Agent Router · Order | *"I'm Ravi, please book 2 eggless plum cakes for tomorrow."* | `order` | "Sure, Ravi! Could you let me know the exact pickup date for your 2 egg-less plum cakes?" | **PASS [OK]** |
| **ROUTER-03** | Multi-Agent Router · Other | *"Good morning! Beautiful weather today."* | `other` | "Hello from Sweet Crumbs Home Bakery! I can assist you with cake prices, bakery hours, ordering treats, or our policies..." | **PASS [OK]** |
| **ROUTER-04** | Multi-Agent Router · Allergens | *"Is the plum cake nut-free? My son has a peanut allergy."* | `faq` | "The plum cake contains nuts (and dried fruits), so it isn’t nut-free. If you need a nut-free option, our cupcakes and chocolate cake are safe choices..." | **PASS [OK]** |

### 📈 Verification Score:
- **Total Tests Executed:** 6
- **Passed:** 6
- **Failed:** 0
- **Final Pass Rate:** **100.0%**

---

## 💡 Student 50% "Do It Yourself" Highlights

1. **Wikipedia Integration Without API Keys:**  
   Successfully embedded `WikipediaQueryRun` inside LangGraph's `ToolNode`, verifying that general encyclopedic queries do not require proprietary keys.
2. **Defensive Schema Classification:**  
   Engineered robust intent classification with fallback heuristics to handle model deviations gracefully, preventing 400 schema validation errors.
3. **Dual Graph Implementations:**  
   Implemented both a cyclic tool-calling graph (`ToolNode` + `tools_condition`) and a hierarchical multi-agent workflow (`StateGraph` + `add_conditional_edges`).
4. **Execution Tracing & Streaming:**  
   Integrated `stream_mode="updates"` to inspect the exact state mutation and routing decisions ball-by-ball.
