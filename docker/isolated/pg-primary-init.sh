#!/bin/bash
# Runs once on first start of the primary (docker-entrypoint-initdb.d): a role the replica streams WAL as.
set -euo pipefail
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -c "CREATE ROLE replicator WITH REPLICATION LOGIN PASSWORD 'replpassword'"
echo "host replication replicator all scram-sha-256" >> "$PGDATA/pg_hba.conf"
