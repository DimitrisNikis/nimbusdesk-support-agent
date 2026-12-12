import json
from contextlib import closing
from http.client import HTTPConnection, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, HTTPServer


class ConfirmationRelay(BaseHTTPRequestHandler):
    def do_POST(self):
        headers = {
            "Authorization": self.headers["Authorization"],
            "Idempotency-Key": self.headers["Idempotency-Key"],
        }
        address = getattr(self.server, "upstream_address", ("127.0.0.1", 8000))
        with closing(HTTPConnection(*address, timeout=5)) as upstream:
            upstream.request("POST", self.path, headers=headers)
            response = upstream.getresponse()
            body = response.read()
            status = response.status

        if self.server.drop_next and status == 201:
            self.server.drop_next = False
            self.close_connection = True
            return

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def confirm(relay, path, headers):
    with closing(HTTPConnection(*relay.server_address, timeout=5)) as client:
        client.request("POST", path, headers=headers)
        relay.handle_request()
        response = client.getresponse()
        return response.status, json.load(response)


if __name__ == "__main__":
    import psycopg

    with psycopg.connect(connect_timeout=3, autocommit=True) as db:
        proposal_id = db.execute(
            """
            INSERT INTO nimbus.ticket_proposals
                (user_id, tenant_id, service_id, subject, description, priority)
            VALUES ('alice', 'aurora', 'upload', 'Lost response test',
                    'Check retry after a committed write', 'P2')
            RETURNING proposal_id
            """
        ).fetchone()[0]

        count_sql = "SELECT count(*) FROM nimbus.tickets"
        before = db.execute(count_sql).fetchone()[0]
        path = f"/ticket-proposals/{proposal_id}/confirm"
        headers = {
            "Authorization": "Bearer test-alice",
            "Idempotency-Key": f"lost-response-{proposal_id}",
        }

        with HTTPServer(("127.0.0.1", 0), ConfirmationRelay) as relay:
            relay.drop_next = True

            try:
                confirm(relay, path, headers)
            except RemoteDisconnected:
                assert (
                    not relay.drop_next
                ), "Connection closed before NimbusDesk returned 201"
            else:
                raise AssertionError(
                    "The client unexpectedly received the first response"
                )

            lookup_sql = """
                SELECT ticket_id FROM nimbus.tickets
                WHERE proposal_id = %s AND user_id = %s AND idempotency_key = %s
            """
            params = (proposal_id, "alice", headers["Idempotency-Key"])
            saved = db.execute(lookup_sql, params).fetchall()
            assert len(saved) == 1, saved
            ticket_id = saved[0][0]
            print(
                f"PASS: client lost the response; database already contains {ticket_id}"
            )

            status, result = confirm(relay, path, headers)
            assert status == 200, (status, result)
            assert result == {"ticket_id": ticket_id}, result

        assert db.execute(lookup_sql, params).fetchall() == [(ticket_id,)]
        after = db.execute(count_sql).fetchone()[0]
        assert after == before + 1, (before, after)
        print(f"PASS: retry returned {ticket_id}; exactly one ticket was created")
