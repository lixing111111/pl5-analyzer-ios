#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IOS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${IOS_DIR}/.." && pwd)"

PY_OUT="${IOS_DIR}/Resources/pl5_python"
DATA_OUT="${IOS_DIR}/Resources/pl5_data"
WEB_OUT="${IOS_DIR}/Resources/web"

mkdir -p "${PY_OUT}" "${DATA_OUT}" "${WEB_OUT}"

for pyfile in \
  pl5_web_app.py \
  pl5_fetch_and_analyze.py \
  pl5_ml_predictor.py \
  pl5_recent_patterns.py \
  pl5_combined_fusion.py
do
  cp "${ROOT_DIR}/${pyfile}" "${PY_OUT}/${pyfile}"
done

for datafile in \
  pl5_history.json \
  pl5_history.csv \
  pl5_history_full.json \
  pl5_history_full.csv
do
  cp "${ROOT_DIR}/${datafile}" "${DATA_OUT}/${datafile}"
done

python3 - "${ROOT_DIR}/pl5_web_app.py" "${WEB_OUT}/index.html" <<'PY'
import ast
import sys
from pathlib import Path

src_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
html_page = None
for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "HTML_PAGE":
                html_page = ast.literal_eval(node.value)
                break
    elif isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name) and node.target.id == "HTML_PAGE" and node.value is not None:
            html_page = ast.literal_eval(node.value)
    if html_page is not None:
        break

if not isinstance(html_page, str) or "<html" not in html_page.lower():
    raise RuntimeError("Failed to extract HTML_PAGE string from pl5_web_app.py")

if "</head>" not in html_page:
    raise RuntimeError("HTML_PAGE missing </head>")
if "<body>" not in html_page:
    raise RuntimeError("HTML_PAGE missing <body>")
if "<script>" not in html_page:
    raise RuntimeError("HTML_PAGE missing inline <script>")

injected = html_page.replace(
    "</head>",
    '  <link rel="stylesheet" href="/ios/ios_styles.css" />\n</head>',
    1,
)
injected = injected.replace("<body>", '<body class="ios-app">', 1)
injected = injected.replace(
    "<script>",
    '<script src="/ios/ios_bridge.js"></script>\n  <script>',
    1,
)

out_path.write_text(injected, encoding="utf-8")
print(f"Synced iOS assets and wrote {out_path} ({len(injected)} chars)")
PY
