import csv
import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
import chromadb
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables safely
load_dotenv(find_dotenv(usecwd=True))

groq_key = os.getenv("GROQ_API_KEY")
gemini_key = os.getenv("GEMINI_API_KEY")

if groq_key:
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, max_retries=3)
elif gemini_key:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
else:
    raise ValueError("Neither GROQ_API_KEY nor GEMINI_API_KEY was found in environment.")

# Unique Business Idea: GreenLeaf Urban Plant & Terrarium Studio
CATALOG = {
    "moss terrarium": 850,
    "succulent bowl": 600,
    "bonsai starter": 1400,
}

HOURS = {
    "monday": "10 am to 7 pm",
    "tuesday": "10 am to 7 pm",
    "wednesday": "10 am to 7 pm",
    "thursday": "10 am to 7 pm",
    "friday": "10 am to 7 pm",
    "saturday": "10 am to 7 pm",
    "sunday": "11 am to 5 pm",
}

FAQS = {
    "delivery": "We hand-deliver within 8 km of the studio. Delivery is Rs 80, free for orders above Rs 1,500.",
    "payment": "We accept UPI and cards. Custom orders above Rs 1,500 require a 50% advance via UPI.",
    "cancellation": "Cancellation is free up to 12 hours before assembly. After that, the advance is non-refundable.",
    "custom": "Custom glass vessels and corporate bulk gifts require 48 hours' notice.",
    "notice": "Standard terrariums and bowls need 24 hours' notice.",
    "pet_safe": "Our moss terrariums and succulent bowls are 100% pet-safe and non-toxic to cats and dogs.",
    "care": "Every order includes a printed misting and indirect-sunlight care guide.",
    "gift_note": "A handwritten botanical gift card is complimentary up to 25 words.",
    "workshop": "Weekend DIY terrarium workshops run every Saturday at 4 pm at the studio.",
    "discounts": "Bulk corporate order discounts (10+ units) require the owner's approval.",
    "pickup": "Studio pickup is available during opening hours: Mon-Sat 10 am to 7 pm, Sun 11 am to 5 pm.",
}

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "data", "chroma")
os.makedirs(CHROMA_PATH, exist_ok=True)
client = chromadb.PersistentClient(path=CHROMA_PATH)
faq_collection = client.get_or_create_collection(name="greenleaf_faq")
faq_collection.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))


def save_order(order: dict, path: str | None = None) -> None:
    """Append one owner-approved order to the studio's CSV ledger."""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "data", "orders.csv")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    is_new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "item", "qty", "date", "gift_wrap", "total"]
        )
        if is_new:
            writer.writeheader()
        writer.writerow(order)


@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one studio item.

    Args:
        item: Catalog item, e.g. "moss terrarium", "succulent bowl", or "bonsai starter"
        qty: Quantity requested
    """
    price = CATALOG.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not in our studio catalog. Available items: {', '.join(CATALOG)}."
    return f"{qty} x {item} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check GreenLeaf Studio's opening hours for a given day of the week."""
    hours = HOURS.get(day.lower().strip())
    return f"Open {hours} on {day}." if hours else f"'{day}' is not a valid day of the week."


@tool
def search_faq(question: str) -> str:
    """Search GreenLeaf Studio's policies and FAQs: delivery, payment, cancellation,
    pet-safety, plant care, workshops, gift notes, and custom orders."""
    results = faq_collection.query(query_texts=[question], n_results=3)
    return "\n".join(results["documents"][0])
