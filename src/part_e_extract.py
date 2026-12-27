import sqlite3
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "care.db"


def get_connection():
    """Connect to the project SQLite database."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    return sqlite3.connect(DB_PATH)


def get_customer_context(subscriber_id):
    """
    Extract complete customer information
    for the AI customer care assistant.
    """

    conn = get_connection()

    try:
        # Customer and plan information
        customer_query = """
            SELECT
                s.*,
                p.plan_name,
                p.line,
                p.monthly_price_inr,
                p.data_cap_gb
            FROM subscribers s
            LEFT JOIN plans p
                ON s.plan_id = p.plan_id
            WHERE s.subscriber_id = ?
        """

        customer = pd.read_sql_query(
            customer_query,
            conn,
            params=(subscriber_id,)
        )

        if customer.empty:
            return None

        # Customer support tickets
        ticket_query = """
            SELECT
                ticket_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                text
            FROM tickets
            WHERE subscriber_id = ?
            ORDER BY created_at DESC
            LIMIT 10
        """

        tickets = pd.read_sql_query(
            ticket_query,
            conn,
            params=(subscriber_id,)
        )

        # Monthly usage history
        usage_query = """
            SELECT
                month,
                data_gb
            FROM monthly_usage
            WHERE subscriber_id = ?
            ORDER BY month DESC
            LIMIT 6
        """

        usage = pd.read_sql_query(
            usage_query,
            conn,
            params=(subscriber_id,)
        )

        # Customer's support agent information
        agent_ids = tickets["agent_id"].dropna().unique().tolist()

        agents = pd.DataFrame()

        if agent_ids:
            placeholders = ",".join(["?"] * len(agent_ids))

            agent_query = f"""
                SELECT *
                FROM agents
                WHERE agent_id IN ({placeholders})
            """

            agents = pd.read_sql_query(
                agent_query,
                conn,
                params=tuple(agent_ids)
            )

        return {
            "customer": customer.to_dict(orient="records")[0],
            "tickets": tickets.to_dict(orient="records"),
            "usage_history": usage.to_dict(orient="records"),
            "agents": agents.to_dict(orient="records")
        }

    finally:
        conn.close()


if __name__ == "__main__":

    conn = get_connection()

    try:
        customer_ids = pd.read_sql_query(
            "SELECT subscriber_id FROM subscribers LIMIT 5",
            conn
        )

        print("\nCUSTOMER EXTRACTION TEST")

        for subscriber_id in customer_ids["subscriber_id"]:

            result = get_customer_context(subscriber_id)

            if result:
                print("\nCustomer ID:", subscriber_id)
                print("Customer:", result["customer"]["name"])
                print("Tickets:", len(result["tickets"]))
                print("Usage records:", len(result["usage_history"]))

        print("\nCUSTOMER EXTRACTION COMPLETED")

    finally:
        conn.close()