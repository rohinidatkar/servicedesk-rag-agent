"""Command-line chat. Run:  python app.py   (type 'exit' to quit)"""
from src.agent import ServiceDeskAgent

if __name__ == "__main__":
    agent = ServiceDeskAgent()
    print("Service Desk Assistant ready. Ask about policies, troubleshooting or ticket data.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        print("\nAssistant:", agent.ask(q))
        if agent.trace:
            print("  [tools used:", ", ".join(t["tool"] for t in agent.trace) + "]")
