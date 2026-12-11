#!/usr/bin/env bash
# Prints an access token for the model API, using Keycloak's client credentials grant. Pipe model-api-client's
# secret in, so it never shows in the process list or your shell history. The README shows how.
set -euo pipefail

token_url=https://auth.localhost:8443/realms/platform/protocol/openid-connect/token

if [[ -t 0 ]]; then
  echo "Pipe model-api-client's secret into this script. The README shows how." >&2
  exit 1
fi
# $(cat) drops a trailing newline, which would otherwise become part of the secret.
secret=$(cat)

# printf is a shell builtin, so the secret reaches curl through a pipe, not as an argument.
if ! response=$(printf '%s' "$secret" | curl --silent --show-error --fail-with-body "$token_url" \
  --data grant_type=client_credentials \
  --data client_id=model-api-client \
  --data-urlencode client_secret@-); then
  echo "Keycloak refused: $response" >&2
  exit 1
fi

# A JWT has no quotes, and Keycloak's reply has no spaces, so sed can pick the token out without jq.
token=$(sed -n 's/.*"access_token":"\([^"]*\)".*/\1/p' <<< "$response")
if [[ -z $token ]]; then
  echo "Keycloak's reply has no access_token: $response" >&2
  exit 1
fi
echo "$token"
