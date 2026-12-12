#!/usr/bin/env bash
# Start `make serve`, wait for the API, send one request, then shut everything down.
set -u
cd "$(dirname "$0")/.."
make serve > /tmp/serve.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
curl -s localhost:8080/extract -H 'content-type: application/json' \
  -d '{"text": "hiya can I see the 2 bed in Clapham sat morning? budget £1.2k pcm, got a dog. is parking included?", "today": "2027-01-12"}'
echo
pkill -f "uvicorn propintent.serve" ; pkill -f "vllm serve Qwen/Qwen2.5-3B-Instruct"
sleep 3
