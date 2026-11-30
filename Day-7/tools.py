import csv
import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# Load .env from current directory or any parent directory
load_dotenv(find_dotenv(usecwd=True))

# Resilient LLM initialization (primary Groq, secondary Gemini fallback)
groq_key = os.getenv("GROQ_API_KEY")
gemini_key = os.getenv("GEMINI_API_KEY")

if groq_key:
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, max_retries=3)
elif gemini_key:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
else:
    raise ValueError("Neither GROQ_API_KEY nor GEMINI_API_KEY was found in environment.")

MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80
}

def save_order(order: dict, path: str = "data/orders.csv") -> None:
    """Append one approved order to the persistent orders CSV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "item", "qty", "date", "eggless", "total"])
        if is_new:
            writer.writeheader()
        writer.writerow(order)
