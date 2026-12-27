import sys
import time
import pandas as pd

from pathlib import Path
from requests.exceptions import Timeout

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from mock_api import MockTicketAPI

TOKEN = "demo-key"
PAGE_SIZE = 100
MAX_RETRIES = 5


def fetch_tickets(api):

    headers = {
        "Authorization": f"Bearer {TOKEN}"
    }

    all_tickets = []
    page = 1

    while True:

        for attempt in range(MAX_RETRIES):

            try:

                response = api.get(
                    page=page,
                    per_page=PAGE_SIZE,
                    headers=headers
                )

                if response.status_code == 429:

                    wait = int(
                        response.headers.get("Retry-After", 2)
                    )

                    print(f"Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                    continue

                if response.status_code != 200:
                    raise RuntimeError(
                        f"API error: {response.status_code}"
                    )

                records = response.json()
                break

            except Timeout:

                if attempt == MAX_RETRIES - 1:
                    raise

                wait = 2 ** attempt
                print(f"Timeout. Retrying in {wait}s...")
                time.sleep(wait)

        else:
            raise RuntimeError(
                f"Failed to fetch page {page}"
            )

        if not records:
            break

        all_tickets.extend(records)

        page += 1

    return all_tickets


def main():

    api = MockTicketAPI(
        str(BASE_DIR / "data" / "ticket_store.json")
    )

    tickets = fetch_tickets(api)

    df = pd.DataFrame(tickets)

    output = BASE_DIR / "data" / "raw" / "tickets.csv"

    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    print("\nINGESTION COMPLETE")
    print("Fetched records:", len(df))
    print("Unique tickets:", df["ticket_id"].nunique())
    print("Duplicate tickets:", df["ticket_id"].duplicated().sum())
    print("Saved:", output)


if __name__ == "__main__":
    main()