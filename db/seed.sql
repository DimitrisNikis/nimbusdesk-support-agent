CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS nimbus;

CREATE TEMP TABLE seed_state ON COMMIT DROP AS
SELECT pg_read_file('/fixtures/service_state.json')::jsonb AS data;

CREATE TABLE IF NOT EXISTS nimbus.accounts (
    tenant_id text PRIMARY KEY,
    name text NOT NULL,
    plan text NOT NULL,
    region text NOT NULL,
    storage_used_gib integer NOT NULL,
    storage_limit_gib integer NOT NULL
);

INSERT INTO nimbus.accounts
SELECT *
FROM jsonb_populate_recordset(
    NULL::nimbus.accounts,
    (SELECT data -> 'accounts' FROM seed_state)
)
ON CONFLICT (tenant_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS nimbus.identities (
    user_id text PRIMARY KEY,
    tenant_id text NOT NULL REFERENCES nimbus.accounts (tenant_id),
    role text NOT NULL CHECK (role IN ('user', 'operator'))
);

INSERT INTO nimbus.identities
SELECT *
FROM jsonb_populate_recordset(
    NULL::nimbus.identities,
    (SELECT data -> 'identities' FROM seed_state)
)
ON CONFLICT (user_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS nimbus.service_statuses (
    service_id text NOT NULL,
    region text NOT NULL,
    status text NOT NULL CHECK (status IN ('operational', 'degraded', 'outage')),
    incident_id text,
    description text NOT NULL,
    PRIMARY KEY (service_id, region)
);

INSERT INTO nimbus.service_statuses
SELECT *
FROM jsonb_populate_recordset(
    NULL::nimbus.service_statuses,
    (SELECT data -> 'service_statuses' FROM seed_state)
)
ON CONFLICT (service_id, region) DO NOTHING;

CREATE UNIQUE INDEX IF NOT EXISTS identities_user_tenant_idx
ON nimbus.identities (user_id, tenant_id);

CREATE TABLE IF NOT EXISTS nimbus.tickets (
    ticket_id text PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    status text NOT NULL,
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES nimbus.identities (user_id, tenant_id)
);

INSERT INTO nimbus.tickets
SELECT *
FROM jsonb_populate_recordset(
    NULL::nimbus.tickets,
    (SELECT data -> 'tickets' FROM seed_state)
)
ON CONFLICT (ticket_id) DO NOTHING;

GRANT USAGE ON SCHEMA nimbus TO nimbus_api;
GRANT SELECT ON nimbus.identities, nimbus.accounts, nimbus.service_statuses, nimbus.tickets TO nimbus_api;

CREATE TABLE IF NOT EXISTS nimbus.ticket_proposals (
    proposal_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    FOREIGN KEY (user_id, tenant_id)
        REFERENCES nimbus.identities (user_id, tenant_id)
);

GRANT SELECT, INSERT ON nimbus.ticket_proposals TO nimbus_api;

ALTER TABLE nimbus.tickets
    ADD COLUMN IF NOT EXISTS proposal_id uuid
        REFERENCES nimbus.ticket_proposals (proposal_id),
    ADD COLUMN IF NOT EXISTS idempotency_key text;

CREATE UNIQUE INDEX IF NOT EXISTS tickets_proposal_idx
ON nimbus.tickets (proposal_id);

CREATE UNIQUE INDEX IF NOT EXISTS tickets_user_idempotency_idx
ON nimbus.tickets (user_id, idempotency_key);

GRANT INSERT ON nimbus.tickets TO nimbus_api;

ALTER TABLE nimbus.ticket_proposals
    ADD COLUMN IF NOT EXISTS superseded_by uuid
        REFERENCES nimbus.ticket_proposals (proposal_id);

GRANT UPDATE (superseded_by) ON nimbus.ticket_proposals TO nimbus_api;

ALTER TABLE nimbus.ticket_proposals
    ADD COLUMN IF NOT EXISTS dialog_id uuid;

CREATE INDEX IF NOT EXISTS ticket_proposals_dialog_idx
ON nimbus.ticket_proposals (user_id, dialog_id)
WHERE dialog_id IS NOT NULL AND superseded_by IS NULL;