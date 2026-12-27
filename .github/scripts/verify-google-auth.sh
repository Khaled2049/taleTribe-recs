#!/usr/bin/env bash
# Read-only check of a workflow's Google Cloud identity. Prints outcomes only,
# never response bodies or tokens, because Actions logs may be public.
set -euo pipefail

: "${ACCESS_TOKEN:?}" "${PROVIDER:?}" "${SERVICE_ACCOUNT:?}" "${OTHER_PROVIDER:?}"
: "${OTHER_ACCOUNT:?}" "${OWN_SERVICE:?}" "${OTHER_SERVICE:?}"
: "${ACTIONS_ID_TOKEN_REQUEST_URL:?}" "${ACTIONS_ID_TOKEN_REQUEST_TOKEN:?}"

SERVICES=https://run.googleapis.com/v2/projects/story-6f89f/locations/us-central1/services
body=$(mktemp)
trap 'rm -f "$body"' EXIT

# request TOKEN URL [JSON]. Sets $code. A network failure stops the script,
# so it can never be mistaken for a denial.
request() {
  local args=(-sS --max-time 20 -o "$body" -w '%{http_code}')
  if [ -n "$1" ]; then args+=(-H "Authorization: Bearer $1"); fi
  if [ $# -gt 2 ]; then args+=(-H 'Content-Type: application/json' -d "$3"); fi
  code=$(curl "${args[@]}" "$2")
}

# expect LABEL CODE [JQ_FILTER WANT]
expect() {
  local got=''
  if [ $# -gt 2 ]; then got=$(jq -r "$3" "$body" 2>/dev/null || true); fi
  if [ "$code" != "$2" ] || [ "$got" != "${4:-}" ]; then
    echo "FAIL: $1 (HTTP $code)"
    exit 1
  fi
  echo "PASS: $1 (HTTP $code${got:+, $got})"
}

# exchange PROVIDER. Trades a fresh GitHub token at Google's token service.
exchange() {
  local github
  request "$ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
    "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=https://iam.googleapis.com/$1"
  if [ "$code" != 200 ]; then echo "FAIL: GitHub token request (HTTP $code)"; exit 1; fi
  github=$(jq -er .value "$body")
  echo "::add-mask::$github"
  request '' https://sts.googleapis.com/v1/token "$(jq -nc --arg a "//iam.googleapis.com/$1" --arg t "$github" '{
    grantType: "urn:ietf:params:oauth:grant-type:token-exchange", audience: $a,
    scope: "https://www.googleapis.com/auth/cloud-platform",
    requestedTokenType: "urn:ietf:params:oauth:token-type:access_token",
    subjectToken: $t, subjectTokenType: "urn:ietf:params:oauth:token-type:jwt"}')"
}

# impersonate ACCOUNT, using the federated token.
impersonate() {
  request "$federated" \
    "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/$1:generateAccessToken" \
    '{"scope":["https://www.googleapis.com/auth/cloud-platform"],"lifetime":"300s"}'
}

request "$ACCESS_TOKEN" "$SERVICES/$OWN_SERVICE"
expect "reads its own service" 200
request "$ACCESS_TOKEN" "$SERVICES/$OTHER_SERVICE"
expect "is denied another service" 403 .error.status PERMISSION_DENIED

exchange "$PROVIDER"
expect "own provider accepts this job" 200
federated=$(jq -er .access_token "$body")
echo "::add-mask::$federated"
impersonate "$SERVICE_ACCOUNT"
expect "impersonates its own account" 200
echo "::add-mask::$(jq -er .accessToken "$body")"
impersonate "$OTHER_ACCOUNT"
expect "is denied another repository's account" 403 .error.status PERMISSION_DENIED

exchange "${PROVIDER%/workloadIdentityPools/*}/workloadIdentityPools/$OTHER_PROVIDER"
expect "other environment's provider rejects this job" 400 \
  '.error + ": " + .error_description' \
  'unauthorized_client: The given credential is rejected by the attribute condition.'
