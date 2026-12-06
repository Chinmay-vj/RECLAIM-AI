\set ON_ERROR_STOP on
\getenv application_password RECLAIM_RAG_POSTGRES_PASSWORD
CREATE ROLE reclaim_rag LOGIN PASSWORD :'application_password';
REVOKE CONNECT ON DATABASE reclaim_ai FROM PUBLIC;
GRANT CONNECT ON DATABASE reclaim_ai TO reclaim_rag;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE, CREATE ON SCHEMA public TO reclaim_rag;
