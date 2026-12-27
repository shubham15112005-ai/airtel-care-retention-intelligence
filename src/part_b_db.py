import sqlite3
import pandas as pd

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

DB_PATH = BASE / "data" / "care.db"
CLEAN = BASE / "data" / "clean"
DATA = BASE / "data"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)


def create_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("PRAGMA foreign_keys = ON")

    cursor = conn.cursor()

    # Plans
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS plans (
        plan_id TEXT PRIMARY KEY,
        plan_name TEXT,
        line TEXT,
        monthly_price_inr REAL,
        data_cap_gb REAL
    )
    """)

    # Subscribers
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS subscribers (
        subscriber_id TEXT PRIMARY KEY,
        name TEXT,
        phone TEXT,
        city TEXT,
        plan_id TEXT,
        contract TEXT,
        tenure_months INTEGER,
        monthly_charges_inr REAL,
        total_billed_inr REAL,
        support_calls_30d INTEGER,
        autopay BOOLEAN,
        signup_date TEXT,
        last_updated TEXT,
        churned INTEGER,
        FOREIGN KEY(plan_id) REFERENCES plans(plan_id)
    )
    """)

    # Agents
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS agents (
        agent_id TEXT PRIMARY KEY,
        agent_name TEXT,
        city TEXT
    )
    """)

    # Tickets
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id TEXT PRIMARY KEY,
        subscriber_id TEXT,
        agent_id TEXT,
        created_at TEXT,
        category TEXT,
        channel TEXT,
        priority TEXT,
        status TEXT,
        resolution_hours REAL,
        FOREIGN KEY(subscriber_id)
            REFERENCES subscribers(subscriber_id),
        FOREIGN KEY(agent_id)
            REFERENCES agents(agent_id)
    )
    """)

    # Monthly usage
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS monthly_usage (
        subscriber_id TEXT,
        month TEXT,
        data_gb REAL,
        PRIMARY KEY(subscriber_id, month),
        FOREIGN KEY(subscriber_id)
            REFERENCES subscribers(subscriber_id)
    )
    """)

    conn.commit()

    return conn


def load_table(conn, filename, table):

    df = pd.read_csv(filename)

    df.to_sql(
        table,
        conn,
        if_exists="replace",
        index=False
    )

    print(f"Loaded {table}: {len(df)} rows")


def main():

    conn = create_database()

    load_table(
        conn,
        DATA / "plans.csv",
        "plans"
    )

    load_table(
        conn,
        CLEAN / "subscribers.csv",
        "subscribers"
    )

    load_table(
        conn,
        DATA / "agents.csv",
        "agents"
    )

    load_table(
        conn,
        CLEAN / "tickets.csv",
        "tickets"
    )

    load_table(
        conn,
        CLEAN / "monthly_usage.csv",
        "monthly_usage"
    )

    conn.execute("PRAGMA foreign_keys = ON")

    conn.commit()

    print("\nDATABASE CREATED SUCCESSFULLY")

    print("Database:", DB_PATH)

    conn.close()


if __name__ == "__main__":
    main()