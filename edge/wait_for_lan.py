"""Wait for the dedicated Ethernet address before binding the camera HTTP server."""
import argparse
import json
import shutil
import subprocess
import time


def address_ready(interface, address, ip_command):
    try:
        result = subprocess.run([ip_command, "-j", "-4", "addr", "show", "dev", interface],
                                check=True, capture_output=True, text=True, timeout=3)
        return any(info.get("local") == address and info.get("family") == "inet"
                   for link in json.loads(result.stdout)
                   for info in link.get("addr_info", ()))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interface", default="eth0")
    p.add_argument("--address", default="10.77.0.2")
    p.add_argument("--seconds", type=float, default=30)
    a = p.parse_args()
    ip_command = shutil.which("ip")
    if not ip_command:
        p.exit(1, "iproute2 not found\n")
    end = time.monotonic() + max(0, a.seconds)
    print(f"Waiting for {a.interface} address {a.address}", flush=True)
    while True:
        if address_ready(a.interface, a.address, ip_command):
            print(f"Dedicated LAN ready: {a.interface} {a.address}", flush=True)
            return 0
        if time.monotonic() >= end:
            print("Dedicated LAN not configured/ready; systemd can retry.", flush=True)
            return 1
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
