#!/usr/bin/env bash
set -euo pipefail
bin_dir="$CTNS_XVFB/usr/bin"
export DISPLAY=:42
LD_LIBRARY_PATH="$CTNS_XVFB/usr/lib/x86_64-linux-gnu" "$bin_dir/Xvfb" "$DISPLAY" -screen 0 1280x900x24 -nolisten tcp -noreset > "$1/xvfb.log" 2>&1 &
display_pid=$!
cy_pid=
clean_up() {
    kill "$display_pid" 2>/dev/null || true
    if [[ -n "$cy_pid" ]]; then
        kill -- "-$cy_pid" 2>/dev/null || true
    fi
}
trap clean_up EXIT
for attempt in {1..25}; do
    if xset -q > /dev/null 2>&1; then break; fi
    if ! kill -0 "$display_pid" 2>/dev/null; then cat "$1/xvfb.log"; exit 1; fi
    sleep 0.4
done
cp -a /home/attila/Cytoscape_v3.9.1 "$1/tmp/Cytoscape"
mkdir -p "$1/tmp/Cytoscape/sampleData"
export _JAVA_OPTIONS="-Duser.home=$HOME -Djava.io.tmpdir=$TMPDIR -Djdk.util.zip.disableZip64ExtraFieldValidation=true"
mkdir -p "$HOME/CytoscapeConfiguration"
printf 'cyrest.version=3.12.3\nrest.port=1234\nviewThreshold=300000\n' > "$HOME/CytoscapeConfiguration/cytoscape3.props"
ready=0
cd -- "$1/tmp/Cytoscape"
for launch in 1 2; do
    setsid "$1/tmp/Cytoscape/cytoscape.sh" server -P "$HOME/CytoscapeConfiguration/cytoscape3.props" -R 1234 >> "$1/cytoscape.log" 2>&1 &
    cy_pid=$!
    for attempt in {1..90}; do
        if curl -fsS --max-time 1 http://127.0.0.1:1234/v1/version > "$1/cytoscape-version.json" 2>/dev/null; then
            ready=1
            break 2
        fi
        if ! kill -0 "$cy_pid" 2>/dev/null; then break; fi
        sleep 0.5
    done
    ss -ltn >> "$1/cytoscape.log" 2>&1 || true
    kill -- "-$cy_pid" 2>/dev/null || true
    wait "$cy_pid" 2>/dev/null || true
done
if [[ "$ready" == 0 ]]; then
    tail -n 25 "$1/cytoscape.log"
    exit 1
fi
shift
"$@"
