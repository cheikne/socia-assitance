#!/bin/sh
# Dumps the Postgres DB running in the `db` compose service to a timestamped
# file. Run from the deploy/ directory (crontab example in README.md).
set -e

cd "$(dirname "$0")"
mkdir -p backups

STAMP=$(date +%Y%m%d-%H%M%S)
docker compose exec -T db pg_dump -U "$(grep ^POSTGRES_USER .env | cut -d= -f2)" \
  "$(grep ^POSTGRES_DB .env | cut -d= -f2)" > "backups/${STAMP}.sql"

# Keep the last 14 backups.
ls -1t backups/*.sql | tail -n +15 | xargs -r rm --
