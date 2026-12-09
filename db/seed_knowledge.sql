CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.documents (
    document_id text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    title text NOT NULL,
    text text NOT NULL,
    scope text NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id text REFERENCES nimbus.accounts (tenant_id),
    status text NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind text NOT NULL,
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public') = (tenant_id IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS documents_one_current_idx
ON rag.documents (document_id)
WHERE status = 'current';

CREATE TEMP TABLE incoming_documents ON COMMIT DROP AS
SELECT doc.*
FROM string_to_table(
    pg_read_file('/fixtures/knowledge.jsonl'), E'\n'
) AS lines(line)
CROSS JOIN LATERAL jsonb_populate_record(
    NULL::rag.documents, NULLIF(btrim(lines.line, E' \t\r'), '')::jsonb
) AS doc
WHERE btrim(lines.line, E' \t\r') <> '';

UPDATE rag.documents AS d
SET status = 'obsolete'
WHERE d.status = 'current'
  AND NOT EXISTS (
      SELECT 1
      FROM incoming_documents AS i
      WHERE i.document_id = d.document_id
        AND i.version = d.version
        AND i.status = 'current'
  );

INSERT INTO rag.documents AS d
SELECT * FROM incoming_documents
ON CONFLICT (document_id, version) DO UPDATE
SET title = EXCLUDED.title,
    text = EXCLUDED.text,
    scope = EXCLUDED.scope,
    tenant_id = EXCLUDED.tenant_id,
    status = EXCLUDED.status,
    source_kind = EXCLUDED.source_kind
WHERE d IS DISTINCT FROM EXCLUDED;

CREATE OR REPLACE FUNCTION rag.visible_documents_for(p_user_id text)
RETURNS SETOF rag.documents
LANGUAGE sql
STABLE
AS $$
    SELECT d.*
    FROM nimbus.identities AS i
    JOIN rag.documents AS d ON (
        d.scope = 'public'
        OR (
            d.tenant_id = i.tenant_id
            AND (
                d.scope = 'tenant'
                OR (d.scope = 'operator' AND i.role = 'operator')
            )
        )
    )
    WHERE i.user_id = p_user_id
      AND d.status = 'current';
$$;

CREATE TABLE IF NOT EXISTS rag.chunks (
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL CHECK (chunk_id > 0),
    chunk_text text NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id),
    FOREIGN KEY (document_id, version)
        REFERENCES rag.documents (document_id, version)
        ON DELETE CASCADE
);

CREATE OR REPLACE FUNCTION rag.split_document(p_text text)
RETURNS TABLE (chunk_id integer, chunk_text text)
LANGUAGE sql
IMMUTABLE
AS $$
    SELECT m.position::integer, m.parts[1]
    FROM regexp_matches(p_text, '\S+(?:\s+\S+){0,63}', 'g')
         WITH ORDINALITY AS m(parts, position);
$$;

CREATE TEMP TABLE incoming_chunks ON COMMIT DROP AS
SELECT d.document_id, d.version, c.chunk_id, c.chunk_text
FROM rag.documents AS d
CROSS JOIN LATERAL rag.split_document(d.text) AS c;

DELETE FROM rag.chunks AS c
WHERE NOT EXISTS (
    SELECT 1
    FROM incoming_chunks AS i
    WHERE (i.document_id, i.version, i.chunk_id)
        = (c.document_id, c.version, c.chunk_id)
);

INSERT INTO rag.chunks AS c (document_id, version, chunk_id, chunk_text)
SELECT document_id, version, chunk_id, chunk_text
FROM incoming_chunks
ON CONFLICT (document_id, version, chunk_id) DO UPDATE
SET chunk_text = EXCLUDED.chunk_text
WHERE c.chunk_text IS DISTINCT FROM EXCLUDED.chunk_text;