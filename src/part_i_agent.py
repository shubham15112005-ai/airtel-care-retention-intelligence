from part_h_rag import CustomerRAG
from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)


class CustomerSupportAgent:

    def __init__(self):

        self.rag = CustomerRAG()
        self.history = []

    def detect_intent(self, question):

        q = question.lower()

        intents = {
            "billing": ["bill", "charged", "payment", "refund", "money"],
            "technical": ["router", "internet", "speed", "wifi", "connection", "outage"],
            "plan": ["plan", "upgrade", "downgrade", "data", "recharge"],
            "roaming": ["roaming", "international", "travel"],
            "cancellation": ["cancel", "disconnect", "closure"],
            "account": ["sim", "number", "port", "autopay"]
        }

        for intent, keywords in intents.items():

            if any(word in q for word in keywords):
                return intent

        return "general"

    def classify_priority(self, question):

        q = question.lower()

        urgent_keywords = [
            "urgent",
            "emergency",
            "not working",
            "completely down",
            "no internet"
        ]

        if any(word in q for word in urgent_keywords):
            return "High"

        return "Normal"

    def process(self, question):

        intent = self.detect_intent(question)

        priority = self.classify_priority(question)

        response = self.rag.generate_answer(question)

        result = {
            "question": question,
            "intent": intent,
            "priority": priority,
            "answer": response["answer"],
            "source": response["source"],
            "confidence": response["confidence"]
        }

        if priority == "High" or response["source"] == "No reliable source found":

            result["action"] = "Human support escalation"

        else:

            result["action"] = "Automated resolution"

        self.history.append(result)

        return result

    def save_history(self):

        output = OUTPUT / "agent_interactions.json"

        with open(output, "w", encoding="utf-8") as file:

            json.dump(
                self.history,
                file,
                indent=4
            )

        print(f"\nInteraction history saved: {output}")

    def run(self):

        print("\nAIRTEL AGENTIC CUSTOMER SUPPORT")
        print("Type exit to stop.\n")

        while True:

            question = input("Customer: ").strip()

            if question.lower() == "exit":
                break

            if not question:
                continue

            result = self.process(question)

            print("\n--- AGENT DECISION ---")

            print("Intent:", result["intent"])
            print("Priority:", result["priority"])
            print("Answer:", result["answer"])
            print("Source:", result["source"])
            print("Confidence:", result["confidence"])
            print("Action:", result["action"])

            print("-" * 60)

        self.save_history()


if __name__ == "__main__":

    agent = CustomerSupportAgent()

    agent.run()
