# nomongo-t (optional third engine)

[nomongo-t](https://github.com/beardsandbeers/nomongo-t) is a fork of MongoDB's `mongot` that
serves Lucene full-text and vector search over gRPC **without a `mongod`**. The benchmark adds it
as two opt-in engines:

- `nomongot` - classic pre-filtered vector search (the same Lucene engine as the `isolated`
  topology's `mongot`, but reached directly, with no `mongod` coordinator or document fetch).
- `nomongot-stream` - nomongo-t's streaming/resumable filtered walk (`stream: true, limit: k`): a
  third filtering strategy beside pgvector's `iterative_scan` and Lucene's pre-filter + exact
  fallback.

It is not a general database, so it has no OLTP workload and skips the `contention` track.

## 1. Build the image natively

The published image is Linux/amd64 only; on Apple Silicon that would run under emulation and make
latency/throughput meaningless. Build from source instead, which produces an image for the host's
native architecture:

```bash
git clone https://github.com/beardsandbeers/nomongo-t.git
cd nomongo-t
MONGOT_IMAGE=nomongot:local docker compose -f deploy/standalone/compose.yaml build
docker image inspect nomongot:local --format 'arch={{.Architecture}} digest={{index .RepoDigests 0}}'
```

Record the `nomongo-t` git commit (`git -C nomongo-t rev-parse HEAD`) and the image digest in your
run notes; the benchmark pins every other image the same way. The results in this repo were built
from commit `e74b534` for native `arm64`
(`sha256:71b03b0ed8a499723073efcc93dbd1c0bffdb0025817e8e00b18daea33a5e206`). Set
`NOMONGOT_VERSION` in the harness environment to carry that string into `results.json`.

## 2. Start it and copy out the credentials

```bash
COMPOSE_PROFILES=colocated,nomongot docker compose up -d --wait   # or isolated,nomongot
./docker/nomongot/pull-secrets.sh
```

The container generates a TLS certificate and an admin bearer token on first boot and persists them
in its volume. `pull-secrets.sh` copies them to `docker/nomongot/secrets/` (git-ignored), where the
benchmark reads them by default (`BenchConfig.nomongot_ca` / `nomongot_token`).

## 3. Run

```bash
python benchmark.py search --engines pgvector,atlas,nomongot,nomongot-stream --quick
# the headline streaming-filtered comparison (query outside a clustered region):
python benchmark.py filtered --engines pgvector,atlas,nomongot,nomongot-stream \
  --label-mode cluster --query-placement far
```

Override the connection with `--nomongot-address`, `--nomongot-ca`, `--nomongot-token` if you run
the server elsewhere or with your own certificate.
