#!/bin/bash
# Hot standby: clone the primary once, then stream WAL. Vector queries run here.
set -euo pipefail
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  until pg_isready -h pg-primary -p 5432 -U bench; do sleep 1; done
  rm -rf "${PGDATA:?}"/*
  PGPASSWORD=replpassword pg_basebackup -h pg-primary -p 5432 -U replicator -D "$PGDATA" -R -X stream -c fast
  chmod 700 "$PGDATA"
fi
exec postgres "$@"
