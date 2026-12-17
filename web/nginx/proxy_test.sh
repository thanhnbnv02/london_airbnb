#!/bin/sh
# Checks a running website: the pages are served, the three allowed API calls get through,
# and every other API path or method is stopped by nginx.
#
#   web/nginx/proxy_test.sh http://localhost:8081
#
# Prices one listing for real (about $0.001 when the API has an OpenRouter key).
# Exits non-zero if any check fails. An API that is asleep adds about 20 s.

set -u
BASE="${1:?usage: proxy_test.sh BASE_URL}"
BASE="${BASE%/}"
LISTING='{"postcode":"SW2 5BZ","room_type":"Entire home/apt","property_group":"rental_unit","accommodates":2,"bedrooms":1,"beds":1,"bathrooms":1,"bathroom_shared":false,"host_listings_count":1,"amenities":["tv"]}'
failures=0

report() { # report NAME EXPECTED ACTUAL
    if [ "$2" = "$3" ]; then
        echo "PASS $1"
    else
        echo "FAIL $1: expected $2, got $3"
        failures=$((failures + 1))
    fi
}

check() { # check NAME EXPECTED_STATUS CURL_ARGS...
    name="$1"; expected="$2"; shift 2
    report "$name" "$expected" "$(curl -s -o /dev/null -w '%{http_code}' --max-time 150 "$@")"
}

header_has() { # header_has NAME PATH PATTERN
    count=$(curl -s -D - -o /dev/null --max-time 30 "$BASE$2" | grep -ci "$3")
    report "$1" 1 "$count"
}

echo "== website"
check "home page" 200 "$BASE/"
check "How it works opens from its own link" 200 "$BASE/how-it-works"
check "Nerd methodology opens from its own link" 200 "$BASE/methodology?view=nerd"
asset=$(curl -s "$BASE/" | grep -o '/assets/[^"]*\.js' | head -1)
check "built script" 200 "$BASE${asset:-/assets/none-found}"
header_has "script cached for a year" "$asset" 'cache-control: public, max-age=31536000, immutable'
header_has "home page is revalidated" "/" 'cache-control: no-cache'
header_has "content security policy" "/" "content-security-policy: default-src 'self'"
header_has "nosniff" "/" 'x-content-type-options: nosniff'

echo "== allowed API calls"
check "GET /api/health" 200 "$BASE/api/health"
events=$(curl -s -N --max-time 150 -X POST -H 'content-type: application/json' --data "$LISTING" "$BASE/api/predict" | grep '^event: ' | tr '\n' ' ')
report "POST /api/predict streams both events" "event: rates event: explanation " "$events"
check "a bad listing reaches the API's 422" 422 -X POST -H 'content-type: application/json' --data '{}' "$BASE/api/predict"

check "POST /api/postcode accepts a London postcode" 204 -X POST -H 'content-type: application/json' --data '{"postcode":"SW2 5BZ"}' "$BASE/api/postcode"
check "POST /api/postcode refuses Manchester" 422 -X POST -H 'content-type: application/json' --data '{"postcode":"M11AE"}' "$BASE/api/postcode"

echo "== blocked by nginx (never reach the API)"
check "GET /api/predict" 405 "$BASE/api/predict"
check "PUT /api/predict" 405 -X PUT "$BASE/api/predict"
check "GET /api/postcode" 405 "$BASE/api/postcode"
check "POST /api/health" 405 -X POST "$BASE/api/health"
check "GET /api" 404 "$BASE/api"
check "GET /api/" 404 "$BASE/api/"
check "GET /api/docs" 404 "$BASE/api/docs"
check "GET /api/openapi.json" 404 "$BASE/api/openapi.json"
check "GET /api/predict/extra" 404 "$BASE/api/predict/extra"
check "oversized listing" 413 -X POST -H 'content-type: application/json' \
    --data "{\"postcode\":\"$(head -c 9000 /dev/zero | tr '\0' 'a')\"}" "$BASE/api/predict"

if [ "$failures" -gt 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
