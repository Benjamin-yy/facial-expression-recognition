#!/usr/bin/env bash
# 把表情模型（emotion.onnx + config.json）复制到指定目录，供各端打包使用。
# 优先级：环境变量 MODEL_URL/CONFIG_URL（下载） > apps/model/ > docs/model/
set -euo pipefail
DEST="$1"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DEST"
if [ -n "${MODEL_URL:-}" ]; then
  echo "Downloading model from $MODEL_URL"
  curl -fL --retry 3 -o "$DEST/emotion.onnx" "$MODEL_URL"
  if [ -n "${CONFIG_URL:-}" ]; then curl -fL --retry 3 -o "$DEST/config.json" "$CONFIG_URL";
  else cp "$ROOT/docs/model/config.json" "$DEST/config.json"; fi
elif [ -f "$ROOT/apps/model/emotion.onnx" ]; then
  cp "$ROOT/apps/model/emotion.onnx" "$ROOT/apps/model/config.json" "$DEST/"
else
  cp "$ROOT/docs/model/emotion.onnx" "$ROOT/docs/model/config.json" "$DEST/"
fi
[ -f "$ROOT/docs/model/metrics.json" ] && [ ! -f "$DEST/metrics.json" ] && cp "$ROOT/docs/model/metrics.json" "$DEST/" || true
ls -la "$DEST"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); assert c['classes'] and (c.get('inputs') or c.get('input')); print('config ok:', c.get('inputs'), len(c['classes']), 'classes')" "$DEST/config.json"

