#!/bin/sh
# Runs an archive campaign's runner detached in the project's image, with the rig's devices, the Pi's ssh agent and
# the campaign's frozen code, and reports on it or stops it (docs/campaign.md).
# Usage: tools/campaign.sh run|dry-run|status|stop|logs CAMPAIGN.json
# IMAGE, RIG_DEVICES, RIG_GROUPS and MOUNTS override the image, devices, groups and bind mounts below.
set -eu
[ $# -eq 2 ] || { echo "usage: $0 run|dry-run|status|stop|logs CAMPAIGN.json" >&2; exit 2; }
verb=$1
cfg=$(realpath "$2")
field() {
  python3 -c 'import json, os, sys
said = json.load(open(sys.argv[1], encoding="utf-8"))
for key in sys.argv[2].split("."):
    said = said.get(key, {}) if isinstance(said, dict) else {}
said = said if said != {} else sys.argv[3]
print(os.path.normpath(os.path.join(os.path.dirname(sys.argv[1]), os.path.expanduser(said))) if sys.argv[4] == "path" and said else said)' \
    "$cfg" "$1" "$2" "${3:-text}"
}
code=$(field code "" path)
agent=$(field ssh_agent "" path)
image=${IMAGE:-$(field launcher.image syncsummoner:upgrade)}
user=$(field launcher.user "$(id -u):$(id -g)")
name=ss-campaign-$(basename "$(dirname "$cfg")" | tr -c 'A-Za-z0-9_.\n-' _)
[ -n "$code" ] || { echo "$cfg: set code to the frozen code directory the campaign runs" >&2; exit 2; }
set -- --user "$user" -e HOME=/tmp -e PYTHONPATH="$code" -w "$code" --network host --pid host
for mount in ${MOUNTS:-/scratch}; do set -- "$@" -v "$mount:$mount"; done
case $verb in
run)
  [ -n "$agent" ] || { echo "$cfg: set ssh_agent to the directory holding the Pi's agent.sock" >&2; exit 2; }
  set -- "$@" -e SSH_AUTH_SOCK=/ss/agent.sock -v "$agent:/ss" -v "$agent/passwd:/etc/passwd:ro"
  for device in ${RIG_DEVICES:-/dev/video0 /dev/ttyACM0 /dev/snd}; do set -- "$@" --device "$device"; done
  for group in ${RIG_GROUPS:-dialout audio video}; do set -- "$@" --group-add "$group"; done
  exec docker run -d --rm --name "$name" "$@" --entrypoint sh "$image" -c \
    'mkdir -p /tmp/.ssh && cp /ss/config /tmp/.ssh/config 2>/dev/null; exec /venv/bin/python -P -m syncsummoner.campaign run "$1"' \
    campaign "$cfg" ;;
dry-run) exec docker run --rm "$@" --entrypoint /venv/bin/python "$image" -P -m syncsummoner.campaign run "$cfg" --dry-run ;;
status) exec docker run --rm "$@" --entrypoint /venv/bin/python "$image" -P -m syncsummoner.campaign status "$cfg" ;;
stop) exec docker stop --time 120 "$name" ;;
logs) exec docker logs -f "$name" ;;
*) echo "usage: $0 run|dry-run|status|stop|logs CAMPAIGN.json" >&2; exit 2 ;;
esac
