import argparse
import os
from http.client import HTTPException
from uuid import UUID

from nimbusdesk_client import nimbusdesk_request


def main():
    parser = argparse.ArgumentParser(
        description="Confirm a saved NimbusDesk ticket proposal"
    )
    parser.add_argument("proposal_id", type=UUID)
    parser.add_argument("--idempotency-key", required=True)
    args = parser.parse_args()

    token = os.environ.get("NIMBUSDESK_USER_TOKEN")
    if not token:
        parser.exit(1, "Pass NIMBUSDESK_USER_TOKEN to the container.\n")

    key = args.idempotency_key.strip()
    if not key or len(key) > 128:
        parser.error("--idempotency-key must contain 1 to 128 characters")

    try:
        status, result = nimbusdesk_request(
            "POST",
            f"/ticket-proposals/{args.proposal_id}/confirm",
            token,
            success=(200, 201),
            idempotency_key=key,
        )
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    except (OSError, HTTPException) as error:
        parser.exit(
            1, f"Connection error: {error}. Retry with the same idempotency key.\n"
        )

    print(f"HTTP {status}")
    print(f"ticket_id={result['ticket_id']}")


if __name__ == "__main__":
    main()
