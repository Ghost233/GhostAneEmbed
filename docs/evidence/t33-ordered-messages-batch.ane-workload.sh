#!/bin/bash
set -u
export HOME=/tmp/ghostane-t33-home
export CFFIXED_USER_HOME=/tmp/ghostane-t33-home
export TMPDIR=/tmp/ghostane-t33-tmp
EXE=/tmp/ghostane-t33-build/ghost-ane-embed
MODEL=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane
CACHE=/tmp/ghostane-t33-cache
PORT=$(/usr/bin/ruby -rsocket -e 's=TCPServer.new("127.0.0.1",0); puts s.addr[1]; s.close')
LOG=/tmp/ghostane-t33-hw-service-$$.log
"$EXE" -m "$MODEL" --host 127.0.0.1 --port "$PORT" --cache-dir "$CACHE" -c 64 --metrics > "$LOG" 2>&1 &
PID=$!
cleanup() {
  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
}
trap cleanup EXIT
code=000
for i in $(seq 1 1600); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" = "200" ]; then break; fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "service exited early"; cat "$LOG"; exit 1; fi
  sleep 0.25
done
if [ "$code" != "200" ]; then echo "service not ready"; cat "$LOG"; exit 1; fi
BODY='{"messages":[[{"role":"user","content":"hello world"}],[{"role":"user","content":"The quick brown"},{"role":"assistant","content":"fox jumps over the lazy dog."}],[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]}],[{"role":"user","content":"北京今天的天气怎么样？"}]]}'
for i in $(seq 1 10); do
  curl -s -f -o /dev/null -H 'Content-Type: application/json' -d "$BODY" "http://127.0.0.1:$PORT/v1/embeddings" || { echo "warmup failed"; exit 1; }
done
ok=0
for i in $(seq 1 60); do
  if curl -s -f -o /dev/null -H 'Content-Type: application/json' -d "$BODY" "http://127.0.0.1:$PORT/v1/embeddings"; then
    ok=$((ok + 1))
  fi
  if [ -n "${IOREG_BAL:-}" ] && [ "$i" = "20" ]; then
    ioreg -l -w0 -r -c H1xANELoadBalancer > "$IOREG_BAL" 2>&1 || true
    if [ -n "${IOREG_IN:-}" ]; then ioreg -l -w0 -r -c H11ANEIn > "$IOREG_IN" 2>&1 || true; fi
  fi
done
echo "workload: pid=$PID port=$PORT warmup=10/10 nested_batch_requests_ok=$ok/60 vectors=$((ok * 4)) tokens=$((ok * 28)) group_order=[hello world; two-message sentence; two text parts; zh]"
kill -TERM "$PID"
wait "$PID"
rc=$?
echo "service_exit=$rc"
trap - EXIT
rm -f "$LOG"
exit 0
