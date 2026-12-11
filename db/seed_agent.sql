CREATE SCHEMA IF NOT EXISTS agent;

CREATE TABLE IF NOT EXISTS agent.dialogs (
    user_id text NOT NULL REFERENCES nimbus.identities (user_id),
    dialog_id uuid NOT NULL,
    last_turn integer NOT NULL CHECK (last_turn > 0),
    PRIMARY KEY (user_id, dialog_id)
);

CREATE TABLE IF NOT EXISTS agent.dialog_turns (
    user_id text NOT NULL,
    dialog_id uuid NOT NULL,
    turn_no integer NOT NULL CHECK (turn_no > 0),
    question text NOT NULL,
    answer text NOT NULL,
    PRIMARY KEY (user_id, dialog_id, turn_no),
    FOREIGN KEY (user_id, dialog_id)
        REFERENCES agent.dialogs (user_id, dialog_id)
);

GRANT USAGE ON SCHEMA agent TO agent_app;
GRANT SELECT, INSERT ON agent.dialogs, agent.dialog_turns TO agent_app;
GRANT UPDATE (last_turn) ON agent.dialogs TO agent_app;

CREATE TABLE IF NOT EXISTS agent.memory_facts (
    memory_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id text NOT NULL REFERENCES nimbus.identities (user_id),
    memory_key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL DEFAULT 1 CHECK (version > 0),
    is_deleted boolean NOT NULL DEFAULT false,
    UNIQUE (user_id, memory_key)
);

CREATE TABLE IF NOT EXISTS agent.memory_embeddings (
    memory_id uuid PRIMARY KEY REFERENCES agent.memory_facts (memory_id),
    fact_version integer NOT NULL,
    model_id text NOT NULL,
    embedding vector(384) NOT NULL
);

GRANT SELECT, INSERT, UPDATE ON agent.memory_facts, agent.memory_embeddings
TO agent_app;

CREATE TABLE IF NOT EXISTS agent.requests (
    request_id uuid PRIMARY KEY,
    user_id text NOT NULL REFERENCES nimbus.identities (user_id),
    dialog_id uuid NOT NULL,
    status text NOT NULL
        CHECK (status IN ('running', 'completed', 'cancelled', 'failed')),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz,
    first_text_ms integer,
    turn_no integer,
    CHECK ((status = 'running') = (finished_at IS NULL)),
    CHECK ((status = 'completed') = (turn_no IS NOT NULL)),
    FOREIGN KEY (user_id, dialog_id, turn_no)
        REFERENCES agent.dialog_turns (user_id, dialog_id, turn_no)
);

GRANT SELECT, INSERT ON agent.requests TO agent_app;
GRANT UPDATE (status, finished_at, first_text_ms, turn_no)
    ON agent.requests TO agent_app;

ALTER TABLE agent.requests
    ADD COLUMN IF NOT EXISTS idempotency_key text,
    ADD COLUMN IF NOT EXISTS request_hash text;

CREATE UNIQUE INDEX IF NOT EXISTS requests_user_idempotency_idx
ON agent.requests (user_id, idempotency_key);

ALTER TABLE agent.requests
    ADD COLUMN IF NOT EXISTS budget_summary jsonb;

GRANT UPDATE (budget_summary) ON agent.requests TO agent_app;

ALTER TABLE agent.requests
    ADD COLUMN IF NOT EXISTS config_name text,
    ADD COLUMN IF NOT EXISTS prompt_version text;