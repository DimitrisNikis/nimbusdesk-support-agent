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

CREATE TABLE IF NOT EXISTS rag.chunk_embeddings (
    document_id text NOT NULL,
    version integer NOT NULL,
    chunk_id integer NOT NULL,
    model_id text NOT NULL,
    input_hash text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id, model_id),
    FOREIGN KEY (document_id, version, chunk_id)
        REFERENCES rag.chunks (document_id, version, chunk_id)
        ON DELETE CASCADE
);

CREATE OR REPLACE VIEW rag.embedding_inputs AS
SELECT src.document_id, src.version, src.chunk_id, src.passage,
       encode(sha256(convert_to(src.passage, 'UTF8')), 'hex') AS input_hash,
       src.scope, src.source_kind, src.tenant_id
FROM (
    SELECT c.document_id, c.version, c.chunk_id, d.scope, d.source_kind, d.tenant_id,
           'passage: ' || d.title || E'\n' || c.chunk_text AS passage
    FROM rag.chunks AS c
    JOIN rag.documents AS d USING (document_id, version)
    WHERE d.status = 'current'
) AS src;

GRANT USAGE ON SCHEMA rag TO rag_indexer;
GRANT SELECT ON rag.embedding_inputs TO rag_indexer;
GRANT SELECT, INSERT, UPDATE ON rag.chunk_embeddings TO rag_indexer;

CREATE OR REPLACE FUNCTION rag.search_chunks(
    p_user_id text,
    p_query public.vector,
    p_model_id text,
    p_k integer
)
RETURNS TABLE (
    document_id text,
    version integer,
    chunk_id integer,
    title text,
    chunk_text text,
    score double precision
)
LANGUAGE sql
STABLE
STRICT
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
    SELECT e.document_id, e.version, e.chunk_id, d.title, c.chunk_text,
           1.0 - (e.embedding OPERATOR(public.<=>) p_query) AS score
    FROM rag.visible_documents_for(p_user_id) AS d
    JOIN rag.chunks AS c USING (document_id, version)
    JOIN rag.chunk_embeddings AS e USING (document_id, version, chunk_id)
    JOIN rag.embedding_inputs AS i USING (document_id, version, chunk_id)
    WHERE e.model_id = p_model_id
      AND e.input_hash = i.input_hash
    ORDER BY e.embedding OPERATOR(public.<=>) p_query,
             e.document_id, e.version, e.chunk_id
    LIMIT greatest(p_k, 0);
$$;

REVOKE ALL ON FUNCTION rag.search_chunks(text, public.vector, text, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION rag.search_chunks(text, public.vector, text, integer)
TO rag_indexer;
