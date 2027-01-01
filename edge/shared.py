"""Bounded latest-frame IPC: one writer per slot, many readers, no pickle of frames."""
import ctypes
import json
import time


class Slot:
    def __init__(self, ctx, capacity):
        self.capacity = capacity
        self.data = ctx.RawArray(ctypes.c_ubyte, capacity)
        self.meta = ctx.RawArray(ctypes.c_int64, 3)  # sequence, sensor ns, bytes
        self.lock = ctx.Lock()

    def put(self, seq, timestamp, payload):
        view = memoryview(payload).cast("B")
        if not 0 < len(view) <= self.capacity:
            raise ValueError(f"slot overflow: {len(view)} / {self.capacity}")
        if not self.lock.acquire(timeout=2):
            raise RuntimeError("IPC writer lock timeout")
        try:
            memoryview(self.data).cast("B")[:len(view)] = view
            self.meta[:] = (seq, timestamp, len(view))
        finally:
            self.lock.release()

    def get(self, after=0):
        if not self.lock.acquire(timeout=2):
            raise RuntimeError("IPC reader lock timeout")
        try:
            seq, ts, size = self.meta[:]
            if seq <= after or size == 0:
                return None
            return seq, ts, bytes(memoryview(self.data).cast("B")[:size])
        finally:
            self.lock.release()


class Stats:
    def __init__(self, ctx):
        # Own writer per stage. Last progress, count, skipped, failures, time, bytes.
        self.values = ctx.Array("d", 6)

    def update(self, skipped=0, elapsed=0, size=0, failed=0):
        with self.values.get_lock():
            v = self.values
            v[0] = time.monotonic()
            v[1] += 1
            v[2] += skipped
            v[3] += failed
            v[4] = elapsed * 1000
            v[5] += size

    def touch(self):
        """Heartbeat without counting an inference while an optional worker is idle."""
        with self.values.get_lock():
            self.values[0] = time.monotonic()

    def snapshot(self):
        with self.values.get_lock():
            last, count, skipped, failures, ms, byte_count = self.values[:]
        return dict(age_s=round(time.monotonic()-last, 2) if last else None,
                    count=int(count), skipped=int(skipped), failures=int(failures),
                    last_ms=round(ms, 2), bytes=int(byte_count))


def encode_json(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


class FrameRing:
    """Bounded full-resolution history. One writer; exact-ID readers never use stale pixels."""
    def __init__(self, ctx, capacity, count=4):
        if count < 2:
            raise ValueError("frame ring requires at least two slots")
        self.slots = [Slot(ctx, capacity) for _ in range(count)]
        self.latest = ctx.Value(ctypes.c_int64, 0)

    def put(self, seq, timestamp, payload):
        self.slots[seq % len(self.slots)].put(seq, timestamp, payload)
        with self.latest.get_lock():
            self.latest.value = seq

    def get(self, after=0):
        with self.latest.get_lock():
            seq = self.latest.value
        if seq <= after:
            return None
        return self.slots[seq % len(self.slots)].get(after)

    def read_exact(self, seq, timestamp, reader):
        """Apply local reader under the slot lock; return only copied data, never views."""
        slot = self.slots[seq % len(self.slots)]
        if not slot.lock.acquire(timeout=2):
            raise RuntimeError("IPC exact-frame lock timeout")
        try:
            actual, ts, size = slot.meta[:]
            if (actual, ts) != (seq, timestamp) or not size:
                return None
            return reader(memoryview(slot.data).cast("B")[:size])
        finally:
            slot.lock.release()
