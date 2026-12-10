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