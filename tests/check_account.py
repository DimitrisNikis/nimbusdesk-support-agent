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

conn.close()
print("PASS: /account returns Aurora for Alice and 401 without a token")