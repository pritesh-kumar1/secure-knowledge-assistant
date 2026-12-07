#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: sh scripts/docker-key.sh general|hr|finance\n' >&2
    exit 2
fi

team=$1
case "$team" in
    general|hr|finance) ;;
    *) printf 'Unknown team.\n' >&2; exit 2 ;;
esac

umask 077
mkdir -p var
destination="var/$team.key"
temporary=$(mktemp 'var/.client-key.XXXXXX')
trap 'rm -f -- "$temporary"' EXIT

if [ -e "$destination" ] || [ -L "$destination" ]; then
    printf 'Client key file already exists.\n' >&2
    exit 1
fi

if docker compose version >/dev/null 2>&1; then
    compose() { docker compose "$@"; }
else
    compose() { docker-compose "$@"; }
fi

compose exec -T app sh -ec '
    umask 077
    directory=$(mktemp -d)
    trap '\''rm -f -- "$directory/key"; rmdir -- "$directory"'\'' EXIT
    python -m app.keys issue --team "$1" --output "$directory/key"
    cat -- "$directory/key"
' sh "$team" > "$temporary"

test -s "$temporary"
ln -- "$temporary" "$destination"
printf 'Created private client key file: %s\n' "$destination"
