\getenv service_password NIMBUSDESK_DB_PASSWORD

SELECT 'CREATE ROLE nimbus_api LOGIN'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_roles WHERE rolname = 'nimbus_api'
)
\gexec

ALTER ROLE nimbus_api PASSWORD :'service_password';
GRANT CONNECT ON DATABASE nimbusdesk TO nimbus_api;

\getenv indexer_password RAG_INDEX_PASSWORD

SELECT 'CREATE ROLE rag_indexer LOGIN'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_roles WHERE rolname = 'rag_indexer'
)
\gexec

ALTER ROLE rag_indexer PASSWORD :'indexer_password';
GRANT CONNECT ON DATABASE nimbusdesk TO rag_indexer;

\getenv agent_password AGENT_DB_PASSWORD

SELECT 'CREATE ROLE agent_app LOGIN'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_roles WHERE rolname = 'agent_app'
)
\gexec

ALTER ROLE agent_app PASSWORD :'agent_password';
GRANT CONNECT ON DATABASE nimbusdesk TO agent_app;