import json
from http.client import HTTPConnection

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
        region, status, incident_id
    ), result

    print(f"PASS: upload in {region}: {status}, incident={incident_id}")

conn.close()
print("PASS: /account returns Aurora for Alice and 401 without a token")