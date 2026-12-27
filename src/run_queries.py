import sqlite3
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

DB = BASE / "data" / "care.db"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)


QUERIES = {

    # Q1: High billing subscribers
    "q01_filter": """
        SELECT
            subscriber_id,
            name,
            city,
            contract,
            monthly_charges_inr,
            support_calls_30d
        FROM subscribers
        WHERE monthly_charges_inr > 900
        ORDER BY monthly_charges_inr DESC
        LIMIT 15
    """,

    # Q2: Plan summary
    "q02_plan_summary": """
        SELECT
            p.plan_id,
            p.plan_name,
            COUNT(s.subscriber_id) AS subscribers,
            AVG(s.monthly_charges_inr) AS avg_monthly_charges_inr,
            AVG(s.churned) * 100 AS churn_rate_pct
        FROM plans p
        INNER JOIN subscribers s
            ON p.plan_id = s.plan_id
        GROUP BY p.plan_id, p.plan_name
        ORDER BY subscribers DESC
    """,

    # Q3: Plan left join
    "q03_plan_leftjoin": """
        SELECT
            p.plan_id,
            p.plan_name,
            COUNT(s.subscriber_id) AS subscribers
        FROM plans p
        LEFT JOIN subscribers s
            ON p.plan_id = s.plan_id
        GROUP BY p.plan_id, p.plan_name
        ORDER BY p.plan_id
    """,

    # Q4: Idle agents
    "q04_idle_agents": """
        SELECT
            a.agent_id,
            a.agent_name
        FROM agents a
        LEFT JOIN tickets t
            ON a.agent_id = t.agent_id
        WHERE t.ticket_id IS NULL
        ORDER BY a.agent_id
    """,

    # Q5: Set operations
    "q05_set_operations": """
        WITH billing AS (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE LOWER(category) = 'billing'
        ),
        technical AS (
            SELECT DISTINCT subscriber_id
            FROM tickets
            WHERE LOWER(category) = 'technical'
        )
        SELECT
            'billing_only' AS operation,
            COUNT(*) AS n_subscribers
        FROM billing
        WHERE subscriber_id NOT IN (
            SELECT subscriber_id FROM technical
        )

        UNION ALL

        SELECT
            'technical_only',
            COUNT(*)
        FROM technical
        WHERE subscriber_id NOT IN (
            SELECT subscriber_id FROM billing
        )

        UNION ALL

        SELECT
            'union',
            COUNT(*)
        FROM (
            SELECT subscriber_id FROM billing
            UNION
            SELECT subscriber_id FROM technical
        )

        UNION ALL

        SELECT
            'intersection',
            COUNT(*)
        FROM (
            SELECT subscriber_id FROM billing
            INTERSECT
            SELECT subscriber_id FROM technical
        )
    """,

    # Q6: Low billing subscribers
    "q06_low_billing_subscribers": """
        WITH billing AS (
            SELECT
                subscriber_id,
                COUNT(*) AS n_tickets,
                AVG(resolution_hours) AS avg_hours
            FROM tickets
            WHERE LOWER(category) = 'billing'
              AND resolution_hours IS NOT NULL
            GROUP BY subscriber_id
        ),
        overall AS (
            SELECT AVG(resolution_hours) AS overall_avg
            FROM tickets
            WHERE LOWER(category) = 'billing'
              AND resolution_hours IS NOT NULL
        )
        SELECT
            b.subscriber_id,
            b.n_tickets,
            ROUND(b.avg_hours, 2) AS avg_hours
        FROM billing b
        CROSS JOIN overall o
        WHERE b.avg_hours > o.overall_avg
        ORDER BY b.avg_hours DESC, b.subscriber_id
        LIMIT 5
    """,

    # Q7: Top subscribers per city
    "q07_top_per_city": """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC,
                             subscriber_id
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rank_num,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rank_num
            FROM subscribers
        )
        SELECT *
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city, row_num
    """,

    # Q8: Monthly usage trend
    "q08_usage_trend": """
        WITH monthly AS (
            SELECT
                s.city,
                u.month,
                AVG(u.data_gb) AS usage_gb
            FROM monthly_usage u
            INNER JOIN subscribers s
                ON u.subscriber_id = s.subscriber_id
            GROUP BY s.city, u.month
        )
        SELECT
            city,
            month,
            ROUND(usage_gb, 2) AS usage_gb,
            LAG(usage_gb) OVER (
                PARTITION BY city
                ORDER BY month
            ) AS previous_usage_gb
        FROM monthly
        ORDER BY city, month
    """,

    # Q9: Subscriber features
    "q09_features": """
        SELECT
            subscriber_id,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            total_billed_inr,
            support_calls_30d,
            autopay,
            churned
        FROM subscribers
        ORDER BY subscriber_id
    """
}


def main():

    conn = sqlite3.connect(DB)

    print("\nRUNNING SQL QUERIES\n")

    for name, query in QUERIES.items():

        try:

            df = pd.read_sql_query(query, conn)

            output_file = OUTPUT / f"{name}.csv"

            df.to_csv(output_file, index=False)

            print(
                f"{name}: {len(df)} rows | "
                f"Saved: {output_file.name}"
            )

        except Exception as e:

            print(f"ERROR in {name}: {e}")

            raise

    conn.close()

    print("\nALL QUERIES EXECUTED")


if __name__ == "__main__":
    main()