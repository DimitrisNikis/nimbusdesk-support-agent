\getenv service_password NIMBUSDESK_DB_PASSWORD

SELECT 'CREATE ROLE nimbus_api LOGIN'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_roles WHERE rolname = 'nimbus_api'
)
\gexec

ALTER ROLE nimbus_api PASSWORD :'service_password';
GRANT CONNECT ON DATABASE nimbusdesk TO nimbus_api;