import uuid
from langgraph.types import Command
from graph import graph

def run_cli():
    print("=" * 65)
    print("  Sweet Crumbs Bakery - Owner-in-the-Loop Order Terminal")
    print("=" * 65)
    print("Type customer message (e.g., 'I am Ravi, 2 eggless plum cakes for 24 Dec')")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            msg = input("\nCustomer (or 'quit'): ").strip()
            if not msg:
                continue
            if msg.lower() in ("quit", "exit"):
                print("Exiting terminal. Goodbye!")
                break

            config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            result = graph.invoke({"message": msg}, config)

            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                order = payload["order"]
                print("\n" + "-" * 55)
                print(f"[OWNER APPROVAL REQUIRED]")
                print(f"Customer : {order['name']}")
                print(f"Item     : {order['qty']} x {order['item']} (eggless={order['eggless']})")
                print(f"Pickup   : {order['date']}")
                print(f"Total    : Rs {order['total']}")
                print("-" * 55)

                answer = input("Approve this order? (yes / no): ").strip()
                result = graph.invoke(Command(resume=answer), config)

            print(f"\nBot: {result.get('reply')}")

        except Exception as e:
            print("\nBot: Sorry, I couldn't read that order. Please specify name, valid item, quantity, and date.")
            print(f"   [Details: {e}]")

if __name__ == "__main__":
    run_cli()
