BEGIN;

CREATE TEMP TABLE test_vectors ON COMMIT DROP AS
SELECT
    (ARRAY[1, 0] || array_fill(0, ARRAY[382]))::vector AS query_vec,
    (ARRAY[0, 1] || array_fill(0, ARRAY[382]))::vector AS other_vec;

INSERT INTO rag.chunk_embeddings
    (document_id, version, chunk_id, model_id, input_hash, embedding)
SELECT i.document_id, i.version, i.chunk_id, 'test-access', i.input_hash,
       CASE WHEN i.document_id = 'upload_limits' THEN v.other_vec
            ELSE v.query_vec END
FROM rag.embedding_inputs AS i
CROSS JOIN test_vectors AS v
WHERE i.document_id IN ('upload_limits', 'aurora_operator_note', 'borealis_rules');

DO $$
DECLARE
    query_vec vector;
    expected record;
    found text[];
BEGIN
    SELECT v.query_vec INTO query_vec FROM test_vectors AS v;

    FOR expected IN
        SELECT * FROM (VALUES
            ('alice', 'upload_limits', 2),
            ('olga',  'aurora_operator_note', 1),
            ('boris', 'borealis_rules', 1)
        ) AS cases(user_id, document_id, version)
    LOOP
        SELECT array_agg(r.document_id || ':' || r.version)
        INTO found
        FROM rag.search_chunks(expected.user_id, query_vec, 'test-access', 1) AS r;

        IF found IS DISTINCT FROM ARRAY[expected.document_id || ':' || expected.version] THEN
            RAISE EXCEPTION 'user=%, expected=%:%, got=%',
                expected.user_id, expected.document_id, expected.version, found;
        END IF;
    END LOOP;

    IF EXISTS (
        SELECT 1 FROM rag.search_chunks('unknown-user', query_vec, 'test-access', 1)
    ) THEN
        RAISE EXCEPTION 'Unknown user received search results';
    END IF;
END;
$$;

ROLLBACK;