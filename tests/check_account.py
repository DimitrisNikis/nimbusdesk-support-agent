import json
from http.client import HTTPConnection
from uuid import UUID

import psycopg

conn = HTTPConnection("127.0.0.1", 8000, timeout=5)

conn.request("GET", "/account", headers={"Authorization": "Bearer test-alice"})
response = conn.getresponse()
account = json.load(response)

assert response.status == 200, (response.status, account)
assert account == {
    "tenant_id": "aurora",
    "name": "Aurora",
    "plan": "Team",
    "region": "eu",
    "storage_used_gib": 480,
    "storage_limit_gib": 500,
}, account

conn.request("GET", "/account")
response = conn.getresponse()
error = json.load(response)

assert response.status == 401, (response.status, error)
assert response.getheader("WWW-Authenticate") == "Bearer"
assert error == {"error": "unauthorized"}, error
print("PASS: /account returns Aurora for Alice and 401 without a token")


for token, region, status, incident_id in [
    ("test-alice", "eu", "degraded", "INC-17"),
    ("test-boris", "us", "operational", None),
]:
    conn.request(
        "GET",
        "/services/upload/status",
        headers={"Authorization": f"Bearer {token}"},
    )
    response = conn.getresponse()
    result = json.load(response)

    assert response.status == 200, (response.status, result)
    assert result["service_id"] == "upload", result
    assert (result["region"], result["status"], result["incident_id"]) == (
        region,
        status,
        incident_id,
    ), result

    print(f"PASS: upload in {region}: {status}, incident={incident_id}")


for token, ticket_id, owner, status in [
    ("test-alice", "T100", "alice", "open"),
    ("test-alice", "T101", None, None),
    ("test-olga", "T101", "anton", "in_progress"),
    ("test-olga", "T200", None, None),
]:
    conn.request(
        "GET",
        f"/tickets/{ticket_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    response = conn.getresponse()
    result = json.load(response)

    if owner is None:
        assert response.status == 404, (response.status, result)
        assert result == {"error": "ticket_not_found"}, result
    else:
        assert response.status == 200, (response.status, result)
        assert result["ticket_id"] == ticket_id, result
        assert result["user_id"] == owner, result
        assert result["status"] == status, result

    print(f"PASS: {token} GET /tickets/{ticket_id} -> {response.status}")


draft = {
    "service_id": "upload",
    "subject": "Slow upload",
    "description": "File uploads are taking longer than usual.",
    "priority": "P2",
}

with psycopg.connect(connect_timeout=3, autocommit=True) as db:
    count_tickets = "SELECT count(*) FROM nimbus.tickets"
    before = db.execute(count_tickets).fetchone()[0]

    conn.request(
        "POST",
        "/ticket-proposals",
        body=json.dumps(draft),
        headers={
            "Authorization": "Bearer test-alice",
            "Content-Type": "application/json",
        },
    )
    response = conn.getresponse()
    proposal = json.load(response)

    assert response.status == 201, (response.status, proposal)
    raw_id = proposal.pop("proposal_id", None)
    assert isinstance(raw_id, str), f"Expected proposal_id string, got {raw_id!r}"
    proposal_id = UUID(raw_id)

    expected = {"user_id": "alice", "tenant_id": "aurora", **draft}
    assert proposal == expected, proposal

    saved = db.execute(
        """
        SELECT user_id, tenant_id, service_id, subject, description, priority
        FROM nimbus.ticket_proposals
        WHERE proposal_id = %s
        """,
        (proposal_id,),
    ).fetchone()
    assert saved == (
        "alice",
        "aurora",
        draft["service_id"],
        draft["subject"],
        draft["description"],
        draft["priority"],
    ), saved

    after = db.execute(count_tickets).fetchone()[0]
    assert after == before, (before, after)

print("PASS: Alice's proposal was saved without creating a ticket")


def confirm(token, key, proposal_id):
    conn.request(
        "POST",
        f"/ticket-proposals/{proposal_id}/confirm",
        headers={
            "Authorization": f"Bearer {token}",
            "Idempotency-Key": key,
        },
    )
    response = conn.getresponse()
    return response.status, json.load(response)


original_id = proposal_id
draft = {**draft, "description": "Only the file report.csv is affected."}

conn.request(
    "POST",
    f"/ticket-proposals/{original_id}/revisions",
    body=json.dumps(draft),
    headers={
        "Authorization": "Bearer test-alice",
        "Content-Type": "application/json",
    },
)
response = conn.getresponse()
revision = json.load(response)

assert response.status == 201, (response.status, revision)
proposal_id = UUID(revision.pop("proposal_id"))
assert proposal_id != original_id
assert revision == {"user_id": "alice", "tenant_id": "aurora", **draft}, revision

status, result = confirm("test-alice", "stale-1", original_id)
assert status == 409, (status, result)
assert result == {"error": "proposal_superseded"}, result

with psycopg.connect(connect_timeout=3) as db:
    total = db.execute(count_tickets).fetchone()[0]
    assert total == after, (after, total)

print("PASS: revised proposal rejected the old ID and created no ticket")


status, result = confirm("test-olga", "confirm-1", proposal_id)
assert status == 404, (status, result)
assert result == {"error": "proposal_not_found"}, result
print("PASS: Olga cannot confirm Alice's proposal")

status, first = confirm("test-alice", "confirm-1", proposal_id)
assert status == 201, (status, first)
ticket_id = first["ticket_id"]

status, repeated = confirm("test-alice", "confirm-1", proposal_id)
assert status == 200, (status, repeated)
assert repeated == {"ticket_id": ticket_id}, repeated

status, conflict = confirm("test-alice", "confirm-2", proposal_id)
assert status == 409, (status, conflict)
assert conflict == {"error": "confirmation_conflict"}, conflict

with psycopg.connect(connect_timeout=3) as db:
    total = db.execute(count_tickets).fetchone()[0]
    saved = db.execute(
        """
        SELECT ticket_id, user_id, tenant_id, service_id,
               subject, description, priority, status
        FROM nimbus.tickets
        WHERE proposal_id = %s
        """,
        (proposal_id,),
    ).fetchall()

assert total == after + 1, (after, total)
assert saved == [
    (
        ticket_id,
        "alice",
        "aurora",
        draft["service_id"],
        draft["subject"],
        draft["description"],
        draft["priority"],
        "open",
    )
], saved
print("PASS: repeated confirmation returned the same ticket_id and created one ticket")

conn.close()
