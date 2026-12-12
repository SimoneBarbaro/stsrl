"""Game-record shards (append-only, crash-safe) and a Python parser for record summaries.

Shard file `games/shard_NNNNNN.azr` is a sequence of frames:

  b"AZF1" | u32 payload length | u32 crc32(payload) | u32 model version | payload (one AZG1 game record)

The actor only ever appends to its current shard and starts a new shard on every (re)start, so a
torn frame can only be the tail of a shard. Readers stop at an incomplete tail; once a newer shard
exists, the torn tail of an older one is skipped for good.

The AZG1 record layout is defined in sts_lightspeed/az/src/Engine.cpp (GameRecord::serialize).
"""

from __future__ import annotations

import os
import re
import struct
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FRAME = struct.Struct("<4sIII")
FRAME_MAGIC = b"AZF1"
SHARD_RE = re.compile(r"shard_(\d{6})\.azr$")

HEADER = struct.Struct("<4sHQBBBHI")
STEP = struct.Struct("<BBBIffB")
NUM_FLOORS = 55
FLAG_SEARCHED, FLAG_FULL, FLAG_FORCED, FLAG_BATTLE = 1, 2, 4, 8


def shard_path(games_dir: Path, idx: int) -> Path:
    return games_dir / f"shard_{idx:06d}.azr"


def list_shards(games_dir: Path) -> list[int]:
    out = []
    for p in games_dir.glob("shard_*.azr"):
        m = SHARD_RE.search(p.name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


class ShardWriter:
    """Appends game records to a fresh shard; rotates every `rotate_s` seconds."""

    def __init__(self, games_dir: Path, rotate_s: float = 600.0):
        self.games_dir = Path(games_dir)
        self.games_dir.mkdir(parents=True, exist_ok=True)
        self.rotate_s = rotate_s
        self._f = None
        self.idx = -1
        self.opened_at = 0.0
        self.records_written = 0
        self._open_next()

    def _open_next(self) -> None:
        self.close()
        existing = list_shards(self.games_dir)
        self.idx = (existing[-1] + 1) if existing else 0
        self._f = open(shard_path(self.games_dir, self.idx), "ab")
        self.opened_at = time.time()

    def write(self, records: list[bytes], model_version: int) -> None:
        if not records:
            return
        if time.time() - self.opened_at > self.rotate_s:
            self._open_next()
        buf = bytearray()
        for r in records:
            buf += FRAME.pack(FRAME_MAGIC, len(r), zlib.crc32(r), model_version & 0xFFFFFFFF)
            buf += r
        self._f.write(buf)
        self._f.flush()
        self.records_written += len(records)

    def close(self) -> None:
        if self._f is not None:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
            self._f = None


@dataclass
class Frame:
    payload: bytes
    model_version: int
    end_offset: int


def read_frames(path: Path, offset: int = 0, max_frames: int | None = None) -> tuple[list[Frame], int, int]:
    """Reads complete frames from `offset`. Returns (frames, next offset, corrupt frames skipped).

    Stops at an incomplete tail (the writer may still be appending) or at an unparseable header.
    """
    frames: list[Frame] = []
    corrupt = 0
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return frames, offset, 0
    pos = 0
    while len(data) - pos >= FRAME.size:
        magic, length, crc, version = FRAME.unpack_from(data, pos)
        if magic != FRAME_MAGIC:
            break  # garbage: treat as the end of this shard
        if len(data) - pos - FRAME.size < length:
            break  # incomplete tail
        payload = bytes(data[pos + FRAME.size: pos + FRAME.size + length])
        pos += FRAME.size + length
        if zlib.crc32(payload) != crc:
            corrupt += 1
            continue
        frames.append(Frame(payload, version, offset + pos))
        if max_frames is not None and len(frames) >= max_frames:
            break
    return frames, offset + pos, corrupt


class ShardTailer:
    """Follows the shard directory from a cursor (shard index, byte offset)."""

    def __init__(self, games_dir: Path, shard: int = 0, offset: int = 0):
        self.games_dir = Path(games_dir)
        self.shard = shard
        self.offset = offset
        self.corrupt = 0

    @property
    def cursor(self) -> tuple[int, int]:
        return self.shard, self.offset

    def poll(self, max_frames: int = 20000) -> list[Frame]:
        out: list[Frame] = []
        while len(out) < max_frames:
            shards = list_shards(self.games_dir)
            if not shards:
                return out
            if self.shard not in shards:
                later = [s for s in shards if s > self.shard]
                if not later:
                    return out
                self.shard, self.offset = later[0], 0
            frames, self.offset, bad = read_frames(shard_path(self.games_dir, self.shard), self.offset,
                                                   max_frames - len(out))
            self.corrupt += bad
            out.extend(frames)
            if frames and len(out) >= max_frames:
                return out
            later = [s for s in shards if s > self.shard]
            if not frames and later:
                # This shard is finished (a newer one exists) and nothing more is readable.
                self.shard, self.offset = later[0], 0
                continue
            if not frames:
                return out
        return out


# ---------------------------------------------------------------------- record summaries

@dataclass
class GameSummary:
    seed: int
    ascension: int
    won: bool
    final_floor: int
    final_hp: int
    n_steps: int
    n_searched: int
    n_full: int
    n_battle_searched: int
    q_gain_manager: float   # sum over searched manager decisions of (root search value - root net value)
    q_gain_worker: float
    n_manager_searched: int


def parse_record(payload: bytes, with_steps: bool = False):
    magic, version, seed, asc, won, final_floor, final_hp, n = HEADER.unpack_from(payload, 0)
    if magic != b"AZG1" or version != 1:
        raise ValueError("not an AZG1 v1 record")
    pos = HEADER.size
    n_searched = n_full = n_battle = n_mgr = 0
    qg_m = qg_w = 0.0
    steps = [] if with_steps else None
    for _ in range(n):
        idx, na, flags, raw, rv, rnv, has_t = STEP.unpack_from(payload, pos)
        pos += STEP.size
        if has_t:
            pos += na + (NUM_FLOORS + 1) + NUM_FLOORS
        if flags & FLAG_SEARCHED:
            n_searched += 1
            if flags & FLAG_FULL:
                n_full += 1
            if flags & FLAG_BATTLE:
                n_battle += 1
                qg_w += rv - rnv
            else:
                n_mgr += 1
                qg_m += rv - rnv
        if with_steps:
            steps.append((idx, na, flags, raw, rv, rnv, bool(has_t)))
    summary = GameSummary(seed, asc, bool(won), final_floor, final_hp, n, n_searched, n_full, n_battle,
                          qg_m, qg_w, n_mgr)
    return (summary, steps) if with_steps else summary


def iter_all_records(games_dir: Path) -> Iterator[Frame]:
    for idx in list_shards(Path(games_dir)):
        frames, _, _ = read_frames(shard_path(Path(games_dir), idx))
        yield from frames
