#!/bin/bash
# Install systemd unit only; never automatically start, enable, reboot or power off.
set -euo pipefail

if [[ $EUID != 0 ]]; then
    echo "Run: sudo bash install_edge_service.sh (from your engine checkout)" >&2
    exit 1
fi
operator="${1:-${SUDO_USER:-}}"
if [[ ! "$operator" =~ ^[a-z_][a-z0-9_-]*$ || "$operator" == root ]] || ! id "$operator" >/dev/null 2>&1; then
    echo "Specify the existing non-root engine operator account." >&2
    exit 1
fi
edge_dir=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")")
if [[ ! "$edge_dir" =~ ^/[a-zA-Z0-9._/-]+$ ]]; then
    echo "Use a checkout path with simple letters/numbers, slash, underscores, dots and hyphens." >&2
    exit 1
fi
if /usr/bin/systemctl is-active --quiet jrcore-edgeai.service || /usr/bin/systemctl is-active --quiet jrcore-tft.service; then
    echo "Finish recording and stop jrcore-edgeai.service and jrcore-tft.service before replacing its configuration." >&2
    exit 1
fi

for f in main.py wait_for_lan.py jrcore-edgeai.service.in install_safe_shutdown.sh jrcore-tft.service.in tft_live.py tft_preview.py tft_status.py tft_logo.py; do
    test -r "$edge_dir/$f" || { echo "Missing $edge_dir/$f" >&2; exit 1; }
done
# Check required model files as the actual, unprivileged service account.
for f in \
    /usr/share/hailo-models/yolov8s_pose_h8.hef \
    /usr/share/hailo-models/scrfd_2.5g_h8l.hef \
    "$edge_dir/../models/face_landmarks_lite.hef" \
    "$edge_dir/../models/facial_expression_recognition_mobilefacenet_2022july.onnx"; do
    /usr/bin/sudo -u "$operator" -- test -r "$f" || { echo "Model missing/unreadable by $operator: $f" >&2; exit 1; }
done
/usr/bin/sudo -u "$operator" -H -- /usr/bin/python3 "$edge_dir/main.py" --help >/dev/null

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -e "s|@OPERATOR@|$operator|g" -e "s|@EDGE_DIR@|$edge_dir|g" \
    "$edge_dir/jrcore-edgeai.service.in" > "$tmp/jrcore-edgeai.service"
sed -e "s|@OPERATOR@|$operator|g" -e "s|@EDGE_DIR@|$edge_dir|g" \
    "$edge_dir/jrcore-tft.service.in" > "$tmp/jrcore-tft.service"
/usr/bin/systemd-analyze verify "$tmp/jrcore-edgeai.service" "$tmp/jrcore-tft.service"

# Existing, narrow, root-owned poweroff helper; installer itself never triggers it.
bash "$edge_dir/install_safe_shutdown.sh" "$operator"
install -d -o root -g root -m 0755 /etc/jrcore-edgeai
if [[ ! -e /etc/jrcore-edgeai/service.env ]]; then
    cat > "$tmp/service.env" <<'EOF'
# OLED absent at initial deployment. Set ssd1306 only after hardware testing.
JRCORE_OLED=off
JRCORE_OLED_BUS=1
JRCORE_OLED_ADDRESS=0x3c
EOF
    install -o root -g root -m 0644 "$tmp/service.env" /etc/jrcore-edgeai/service.env
fi
install -o root -g root -m 0644 "$tmp/jrcore-edgeai.service" /etc/systemd/system/jrcore-edgeai.service
install -o root -g root -m 0644 "$tmp/jrcore-tft.service" /etc/systemd/system/jrcore-tft.service
/usr/bin/systemctl daemon-reload
echo "Installed jrcore-edgeai.service for $operator in $edge_dir."
echo "Existing service.env, camera calibration and model files are preserved."
echo "Finish/stop any manually started engine before: sudo systemctl start jrcore-edgeai"
echo "After testing: sudo systemctl enable jrcore-tft jrcore-edgeai"
echo "PIN: sudo journalctl -u jrcore-edgeai -b --grep='MicroVision pairing PIN:' -n 1 -o cat"
