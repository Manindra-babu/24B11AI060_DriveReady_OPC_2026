import logging
import os
import uuid
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

LOG_PATH = os.path.join(os.path.dirname(__file__), "team.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
)

from team import graph


def run_cli():
    print("=" * 68)
    print("  GreenLeaf Urban Plant & Terrarium Studio - AI Workforce Terminal")
    print("=" * 68)
    print("Type a customer message, or start with 'Owner:' for marketing requests.")
    print("Type 'quit' to stop.\n")

    while True:
        msg = input("\n> ").strip()
        if not msg:
            continue
        if msg.lower() in ("quit", "exit"):
            break

        config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
        try:
            result = graph.invoke({"message": msg, "done": []}, config)
            if "__interrupt__" in result:
                o = result["__interrupt__"][0].value["order"]
                print(
                    f"\n[OWNER APPROVAL] {o['name']} · {o['qty']} x {o['item']} "
                    f"(gift_wrap={o['gift_wrap']}) · {o['date']} · Rs {o['total']}"
                )
                ans = input("Approve? (yes / no): ").strip()
                result = graph.invoke(Command(resume=ans), config)
            print("\nBot:", result["reply"])
        except GraphRecursionError:
            print("\nBot: Sorry, that took longer than expected. The owner will reply personally.")
        except Exception:
            logging.getLogger("team").exception("error")
            print("\nBot: Sorry, something went wrong. Please try again.")


if __name__ == "__main__":
    run_cli()
