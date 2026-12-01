# 24B11AI060 - DriveReady OPC 2026

**Student Name:** Manindra Babu  
**Roll Number:** 24B11AI060  
**Program:** DriveReady OPC 2026 · AI Agents Workshop (Level 3: Multi-Agent Systems)  

---

## 📁 Repository Structure

```text
24B11AI060_DriveReady_OPC_2026/
├── Day-1/
│   ├── task.py
│   └── README.md
├── Day-2/
│   ├── task.py
│   └── README.md
├── Day-3/
│   ├── task.py
│   └── README.md
├── Day-4/
│   ├── task.py
│   └── README.md
├── Day-5/
│   ├── task.py
│   ├── The_Clockmaker_of_Silverfall.pdf
│   └── README.md
├── Day-6/
│   ├── task.ipynb
│   ├── task.py
│   └── README.md
├── Day-7/
│   ├── app.py
│   ├── graph.py
│   ├── tools.py
│   ├── task.py
│   ├── task.ipynb
│   ├── tests/
│   │   └── test.csv
│   ├── data/
│   │   └── orders.csv
│   └── README.md
└── Day-8/
    ├── app.py
    ├── team.py
    ├── agents.py
    ├── tools.py
    ├── task.py
    ├── task.ipynb
    ├── data/
    │   └── orders.csv
    └── README.md
```

---

## 📅 Daily Progress Tracker

| Day | Topic | Status |
|:---:|:---|:---:|
| **Day-1** | How LLMs Work & First API Call (Sweet Crumbs Artisan Bakery) | ✅ Completed |
| **Day-2** | Prompts, Memory, and the Python Agents Need | ✅ Completed |
| **Day-3** | Your First Agent: What an Agent Is, and LangChain | ✅ Completed |
| **Day-4** | Tools, Structured Output, and Google Sheets | ✅ Completed |
| **Day-5** | Memory and RAG: An Agent That Remembers and Looks Things Up | ✅ Completed |
| **Day-6** | Workflows, Planning, and LangGraph | ✅ Completed |
| **Day-7** | VS Code, Hand-offs and Owner Approval | ✅ Completed |
| **Day-8** | An AI Workforce with a Supervisor (GreenLeaf Urban Plant & Terrarium Studio) | ✅ Completed |

---

## 🧁 Module Summaries

### Day-1: How LLMs Work & First API Call
- **Focus:** Core LLM fundamentals (next-token prediction loop, tokens, temperature dial, context window, statelessness) and preventing hallucination using tailored **Facts and Rules**.
- **Model:** `openai/gpt-oss-120b` via Groq API (`langchain_groq`).
- **Prompt Safety:** Evaluated prompt injection vulnerabilities using `meta-llama/llama-prompt-guard-2-22m`.
- Detailed code and documentation: [`Day-1/`](./Day-1/)

### Day-2: Prompts, Memory, and the Python Agents Need
- **Focus:** Conversational memory management with sliding-window history trimming, few-shot intent classification, structured JSON order extraction, and core Python for agents (`@log_call` decorators, functions with type hints and docstrings, resilient `try / except` handling).
- Detailed code and documentation: [`Day-2/`](./Day-2/)

### Day-3: Your First Agent: What an Agent Is, and LangChain
- **Focus:** Distinguishing chatbots from agents, the four parts of an agent (brain, instructions, tools, memory), the ReAct agent loop, three levels of AI, architecture decision framework (plain code vs one LLM call vs agent), rebuilding with LangChain LCEL, temperature tuning (0.3 vs 0.5 vs 0.7), and automated evaluation with 100% pass rate.
- **Model:** Google Gemini (`gemini-3.5-flash`) via LangChain (`langchain-google-genai`).
- Detailed code and documentation: [`Day-3/`](./Day-3/)

### Day-4: Tools, Structured Output, and Google Sheets
- **Focus:** Equipping agents with external tools using LangChain's `@tool` decorator (`get_price`, `is_open`, `log_order`), function calling execution loop, Pydantic runtime data validation (`BaseModel`, `Literal`, `ge=1`), Google Sheets order persistence via `gspread` (with offline fallback resilience), and execution trace auditing.
- **Model:** Groq (`openai/gpt-oss-20b`) / Gemini (`gemini-3.5-flash`) via LangChain (`langchain.agents.create_agent`).
- Detailed code and documentation: [`Day-4/`](./Day-4/)

### Day-5: Memory and RAG — An Agent That Remembers and Looks Things Up
- **Focus:** Three kinds of memory (conversation, customer, knowledge base), PDF document ingestion via PyMuPDF (`fitz`), chunking with overlap, dense vector embeddings via `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), vector database indexing (ChromaDB & normalized cosine inner-product index), retrieval-augmented generation (RAG) with strict anti-hallucination guardrails, standalone PDF document (`The_Clockmaker_of_Silverfall.pdf`), and multi-turn thread memory isolation using LangGraph `InMemorySaver` with `thread_id`. Single agent Level 2 sign-off with 100% test pass rate.
- **Model:** Groq (`openai/gpt-oss-120b`) / Gemini (`gemini-3.5-flash`) via LangChain (`langchain.agents.create_agent`).
- Detailed code and documentation: [`Day-5/`](./Day-5/)

### Day-6: Workflows, Planning, and LangGraph
- **Focus:** Level 3 Multi-Agent foundations: Workflows vs Agents (train on tracks vs auto-rickshaw), planning techniques (CoT, ReAct, Plan-and-Execute), cyclic tool-calling graph (`ToolNode` and `tools_condition`), free Wikipedia research tool integration (zero API key required), and hierarchical multi-agent router workflow with specialized `faq_agent` and `order_agent` sub-agents using `StateGraph` and `add_conditional_edges`. Full streaming verification with 100% pass rate.
- **Model:** Groq (`openai/gpt-oss-120b`) / Gemini (`gemini-3.5-flash`) via LangGraph (`StateGraph`).
- Detailed code and documentation: [`Day-6/`](./Day-6/)

### Day-7: VS Code, Hand-offs and Owner Approval
- **Focus:** Transitioning to modular project architecture in VS Code, role splitting (Sales & Support vs Operations), typed state hand-off baton using Pydantic (`Order`), human-in-the-loop governance using LangGraph `interrupt()` and `Command(resume=...)` ("no order saved without owner approval"), checkpointing with `InMemorySaver`, and analyzing double-execution side-effect bugs in the "Break It on Purpose" experiment. 100% test pass rate.
- **Model:** Groq (`openai/gpt-oss-120b`) / Gemini (`gemini-2.5-flash`) via LangGraph (`StateGraph`).
- Detailed code and documentation: [`Day-7/`](./Day-7/)

### Day-8: An AI Workforce with a Supervisor
- **Focus:** Level 3 Multi-Agent Sign-off built for a custom business (**GreenLeaf Urban Plant & Terrarium Studio**): Role Cards (Marketing, Sales & Support, Operations), Shared-State Contract (`TeamState` with one-writer-per-key), hybrid Supervisor routing (deterministic code rules first, LLM `Literal` structured judgement second), mandatory `owner_approval` interrupt gate, `GraphRecursionError` safety fuse ("Break It on Purpose"), and persistent audit logging (`team.log`).
- **Model:** Groq (`openai/gpt-oss-120b`) / Gemini (`gemini-2.5-flash`) via LangGraph (`StateGraph`).
- Detailed code and documentation: [`Day-8/`](./Day-8/)
