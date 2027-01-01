#!/bin/bash
# Install only the fixed, root-owned poweroff helper. No network listener,
# no service autostart, no invocation of shutdown during installation.
set -euo pipefail
if [[ $EUID != 0 ]]; then
    echo "Run: sudo bash install_safe_shutdown.sh" >&2
    exit 1
fi
operator="${1:-${SUDO_USER:-}}"
if [[ ! "$operator" =~ ^[a-z_][a-z0-9_-]*$ || "$operator" == root ]] || ! id "$operator" >/dev/null 2>&1; then
    echo "Specify the non-root engine operator account." >&2
    exit 1
fi
test -x /usr/bin/systemctl
test -x /usr/bin/sudo
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/jrcore-poweroff.service" <<'UNIT'
[Unit]
Description=JR-CORE MicroVision queued safe poweroff

[Service]
Type=oneshot
ExecStart=/usr/bin/sleep 15
ExecStart=/usr/bin/systemctl --no-block poweroff
TimeoutStartSec=30
UNIT
printf '%s ALL=(root) NOPASSWD: /usr/bin/systemctl start --no-block jrcore-poweroff.service\n' "$operator" > "$tmp/jrcore-poweroff"
chmod 0440 "$tmp/jrcore-poweroff"
/usr/sbin/visudo -cf "$tmp/jrcore-poweroff"
# The unit never runs repo files as root; only absolute system executables.
install -o root -g root -m 0644 "$tmp/jrcore-poweroff.service" /etc/systemd/system/jrcore-poweroff.service
install -o root -g root -m 0440 "$tmp/jrcore-poweroff" /etc/sudoers.d/jrcore-poweroff
/usr/bin/systemctl daemon-reload
echo "Installed fixed poweroff helper for $operator. No poweroff has been requested."
echo "Launch the engine with --recording-enabled --safe-shutdown."
