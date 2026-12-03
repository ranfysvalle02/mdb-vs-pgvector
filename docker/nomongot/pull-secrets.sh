#!/usr/bin/env bash
# Copy the TLS certificate and admin bearer token that the nomongo-t container generates on its
# first boot out to the host, so the benchmark (and every one of its search/write worker processes)
# can connect. Run once after `docker compose ... up -d --wait` and before running the benchmark.
#
#   ./docker/nomongot/pull-secrets.sh [container_name]
#
set -euo pipefail

container="${1:-bench_nomongot}"
dest="$(cd "$(dirname "$0")" && pwd)/secrets"
mkdir -p "$dest"

echo "waiting for $container to report healthy ..."
for _ in $(seq 1 90); do
  status="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$container" 2>/dev/null || echo missing)"
  [ "$status" = healthy ] && break
  sleep 2
done
if [ "${status:-}" != healthy ]; then
  echo "error: $container is not healthy (status=${status:-missing}); check 'docker logs $container'" >&2
  exit 1
fi

docker cp "$container:/var/lib/mongot/config/server.crt" "$dest/server.crt"
docker cp "$container:/var/lib/mongot/config/admin.token" "$dest/admin.token"
chmod 600 "$dest/admin.token"
echo "wrote $dest/server.crt and $dest/admin.token"
