from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from typing import Optional

from market_models import MarketConfig, ReplayChunk, SnapshotFrame


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ReplayStore:
    def __init__(self, max_runs: int = 12, max_frames_per_run: int = 6_000) -> None:
        self.max_runs = max_runs
        self.max_frames_per_run = max_frames_per_run
        self._runs: "OrderedDict[str, ReplayChunk]" = OrderedDict()

    def create_run(self, config: MarketConfig) -> ReplayChunk:
        record = ReplayChunk(run_id=config.run_id, config=config, created_at=utc_now())
        self._runs[record.run_id] = record
        self._runs.move_to_end(record.run_id)
        self._prune()
        return record

    def append_frame(self, run_id: str, frame: SnapshotFrame) -> None:
        record = self._runs.get(run_id)
        if record is None:
            return
        record.frames.append(frame)
        if len(record.frames) > self.max_frames_per_run:
            record.frames = record.frames[-self.max_frames_per_run :]
        self._runs.move_to_end(run_id)

    def finalize_run(self, run_id: str, final_frame: Optional[SnapshotFrame] = None) -> None:
        record = self._runs.get(run_id)
        if record is None:
            return
        record.final_frame = final_frame
        if final_frame is not None and (not record.frames or record.frames[-1].step_index != final_frame.step_index):
            record.frames.append(final_frame)
        self._runs.move_to_end(run_id)
        self._prune()

    def get_replay(self, run_id: str) -> Optional[ReplayChunk]:
        return self._runs.get(run_id)

    def latest(self) -> Optional[ReplayChunk]:
        if not self._runs:
            return None
        last_key = next(reversed(self._runs))
        return self._runs[last_key]

    def _prune(self) -> None:
        while len(self._runs) > self.max_runs:
            self._runs.popitem(last=False)
