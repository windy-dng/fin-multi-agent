-- Run once on an empty PostgreSQL 16 cluster with psql (Docker entrypoint).
\set ON_ERROR_STOP on
\getenv app_password FIN_APP_PASSWORD
\getenv readonly_password FIN_READONLY_PASSWORD
\getenv langfuse_password LANGFUSE_DB_PASSWORD

BEGIN;
CREATE ROLE fin_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD :'app_password';
CREATE ROLE fin_readonly LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD :'readonly_password';
CREATE ROLE langfuse LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD :'langfuse_password';

REVOKE ALL ON DATABASE :"DBNAME" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"DBNAME" TO fin_app, fin_readonly;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;
CREATE SCHEMA fin_data;
CREATE SCHEMA app_meta;
CREATE SCHEMA langgraph_cp AUTHORIZATION fin_app;

CREATE TABLE fin_data.companies (
    company_id      serial PRIMARY KEY,
    stock_code      varchar(16) UNIQUE NOT NULL CHECK (stock_code ~ '^[0-9]{6}$'),
    company_name    varchar(128) NOT NULL,
    industry_sw1    varchar(64) NOT NULL,
    industry_group  varchar(32) NOT NULL,
    credit_rating   varchar(16),
    split           varchar(16) NOT NULL CHECK (split IN ('train_pool', 'blind_test_pool')),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE fin_data.financial_statements (
    id                  bigserial PRIMARY KEY,
    stock_code          varchar(16) NOT NULL REFERENCES fin_data.companies(stock_code),
    report_year         int NOT NULL,
    report_period       varchar(8) NOT NULL CHECK (report_period IN ('Q1', 'H1', 'Q3', 'FY')),
    scope               varchar(16) NOT NULL CHECK (scope IN ('consolidated', 'parent')),
    currency            varchar(8) NOT NULL DEFAULT 'CNY' CHECK (currency = 'CNY'),
    unit                varchar(16) NOT NULL DEFAULT 'CNY_100M' CHECK (unit = 'CNY_100M'),
    revenue             numeric(18, 4),
    net_profit_parent   numeric(18, 4),
    operating_cash_flow numeric(18, 4),
    capex               numeric(18, 4) CHECK (capex >= 0),
    total_assets        numeric(18, 4),
    total_liabilities   numeric(18, 4),
    current_assets      numeric(18, 4),
    current_liabilities numeric(18, 4),
    cash_and_equiv      numeric(18, 4),
    short_term_debt     numeric(18, 4),
    roe_weighted        numeric(10, 4),
    UNIQUE (stock_code, report_year, report_period, scope)
);
COMMENT ON COLUMN fin_data.financial_statements.report_period IS
    'Flows are cumulative YTD. Balance sheet values are period-end stocks.';
COMMENT ON COLUMN fin_data.financial_statements.net_profit_parent IS
    'Profit attributable to owners of the parent for consolidated accounts; NULL on standalone parent rows.';
COMMENT ON COLUMN fin_data.financial_statements.short_term_debt IS
    'Short-term borrowings plus the current portion of non-current liabilities. NULL if inapplicable.';
COMMENT ON COLUMN fin_data.financial_statements.capex IS
    'Cash paid to acquire or construct fixed assets, intangibles and other long-term assets, positive outflow.';

CREATE TABLE fin_data.credit_facilities (
    facility_id         bigserial PRIMARY KEY,
    source_key          varchar(40) UNIQUE NOT NULL,
    stock_code          varchar(16) NOT NULL REFERENCES fin_data.companies(stock_code),
    facility_type       varchar(32) NOT NULL,
    approved_limit      numeric(18, 4) NOT NULL CHECK (approved_limit > 0),
    used_exposure       numeric(18, 4) NOT NULL CHECK (used_exposure >= 0 AND used_exposure <= approved_limit),
    maturity_date       date NOT NULL,
    risk_classification varchar(16) NOT NULL CHECK (risk_classification IN ('正常','关注','次级','可疑','损失'))
);

CREATE TABLE app_meta.doc_chunks (
    chunk_id        bigserial PRIMARY KEY,
    stock_code      varchar(16) NOT NULL REFERENCES fin_data.companies(stock_code),
    company_name    varchar(128) NOT NULL,
    doc_type        varchar(32) NOT NULL,
    report_year     int NOT NULL,
    report_period   varchar(8) NOT NULL CHECK (report_period IN ('Q1', 'H1', 'Q3', 'FY')),
    scope           varchar(16) NOT NULL CHECK (scope IN ('consolidated', 'parent')),
    section_title   varchar(256) NOT NULL,
    page_no         int NOT NULL CHECK (page_no > 0),
    content         text NOT NULL,
    source          text NOT NULL,
    search_tokens   tsvector NOT NULL,
    embedding       public.vector(1024) NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source, stock_code, report_year, report_period, scope, doc_type, section_title, page_no)
);
CREATE INDEX idx_doc_chunks_hnsw ON app_meta.doc_chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_doc_chunks_fts ON app_meta.doc_chunks USING gin (search_tokens);
CREATE INDEX idx_doc_chunks_filter ON app_meta.doc_chunks (stock_code, report_year, doc_type);

CREATE TABLE app_meta.audit_logs (
    audit_id   bigserial PRIMARY KEY,
    thread_id  varchar(64) NOT NULL,
    user_id    varchar(64) NOT NULL,
    event_type varchar(32) NOT NULL,
    payload    jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX idx_audit_thread ON app_meta.audit_logs (thread_id, audit_id);

REVOKE ALL ON SCHEMA fin_data, app_meta, public FROM fin_readonly;
REVOKE ALL ON ALL TABLES IN SCHEMA fin_data, app_meta FROM fin_readonly;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA fin_data, app_meta FROM fin_readonly;
GRANT USAGE ON SCHEMA fin_data TO fin_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly;
ALTER ROLE fin_readonly SET search_path TO pg_catalog, fin_data;
ALTER ROLE fin_readonly SET default_transaction_read_only = on;
ALTER ROLE fin_readonly SET statement_timeout = '5000ms';

GRANT USAGE ON SCHEMA fin_data, app_meta, public TO fin_app;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA fin_data TO fin_app;
GRANT SELECT, INSERT, UPDATE ON app_meta.doc_chunks TO fin_app;
GRANT SELECT, INSERT ON app_meta.audit_logs TO fin_app;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA fin_data, app_meta TO fin_app;
ALTER ROLE fin_app SET search_path TO langgraph_cp, app_meta, fin_data, public;
COMMIT;

-- The telemetry service runs its own migrations and only owns this separate database.
CREATE DATABASE langfuse OWNER langfuse;
REVOKE ALL ON DATABASE langfuse FROM PUBLIC;
