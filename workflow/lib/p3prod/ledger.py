"""Streaming MRtrix ``-output_seeds`` accepted-track resolver."""

from __future__ import annotations

import csv
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence

from .constants import AnalysisError


@dataclass(frozen=True)
class SeedRow:
    track_index: int
    seed_index: int
    xyz: tuple[float, float, float]
    source_row: int


def _normalise_column(name: str) -> str:
    return "".join(character for character in name.lower() if character.isalnum())


def _header_indices(fields: Sequence[str]) -> Dict[str, int]:
    normalised = {_normalise_column(value): index for index, value in enumerate(fields)}

    def find(*names: str) -> int:
        for name in names:
            if name in normalised:
                return normalised[name]
        raise AnalysisError(
            "output-seeds header lacks one of: {}".format(", ".join(names))
        )

    return {
        "track": find("trackindex"),
        "seed": find("seedindex"),
        "x": find("posx", "seedx", "x"),
        "y": find("posy", "seedy", "y"),
        "z": find("posz", "seedz", "z"),
    }


def _parse_integer(value: str, label: str, row_number: int) -> int:
    try:
        number = float(value)
    except ValueError as exc:
        raise AnalysisError(
            f"invalid {label} at output-seeds row {row_number}: {value!r}"
        ) from exc
    if not math.isfinite(number) or not number.is_integer():
        raise AnalysisError(
            f"{label} must be an integer at output-seeds row {row_number}"
        )
    return int(number)


def _split_csv_line(line: str) -> list[str]:
    fields = next(csv.reader([line], skipinitialspace=True))
    while fields and not fields[-1].strip():
        fields.pop()
    return [field.strip() for field in fields]


def iter_seed_events(path: str) -> Iterator[SeedRow]:
    """Parse seed events lazily, including MRtrix's commented header."""

    columns: Optional[Dict[str, int]] = None
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for row_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            is_comment = line.startswith("#")
            content = line[1:].strip() if is_comment else line
            fields = _split_csv_line(content)
            if not fields:
                continue
            if _normalise_column(fields[0]) == "trackindex":
                columns = _header_indices(fields)
                continue
            if is_comment:
                continue
            if columns is None and any(character.isalpha() for character in fields[0]):
                columns = _header_indices(fields)
                continue
            active = columns or {"track": 0, "seed": 1, "x": 2, "y": 3, "z": 4}
            required = max(active.values()) + 1
            if len(fields) < required:
                raise AnalysisError(
                    f"output-seeds row {row_number} has {len(fields)} fields; "
                    f"expected at least {required}"
                )
            track_index = _parse_integer(
                fields[active["track"]], "Track_index", row_number
            )
            seed_index = _parse_integer(
                fields[active["seed"]], "Seed_index", row_number
            )
            try:
                xyz = tuple(float(fields[active[axis]]) for axis in ("x", "y", "z"))
            except ValueError as exc:
                raise AnalysisError(
                    f"invalid seed XYZ at output-seeds row {row_number}"
                ) from exc
            if not all(math.isfinite(value) for value in xyz):
                raise AnalysisError(
                    f"non-finite seed XYZ at output-seeds row {row_number}"
                )
            if track_index < 0 or seed_index < 0:
                raise AnalysisError(
                    f"negative track or seed index at output-seeds row {row_number}"
                )
            yield SeedRow(
                track_index=track_index,
                seed_index=seed_index,
                xyz=(xyz[0], xyz[1], xyz[2]),
                source_row=row_number,
            )


class AcceptedSeedStream:
    """Resolve one accepted seed row at a time without retaining the ledger.

    MRtrix logs a non-empty seed event before final status is known. Rejected
    events can therefore repeat the current accepted-track index. The final
    row for index ``i`` is the accepted seed for TCK track ``i``; rows at the
    final TCK count are trailing rejected events.
    """

    def __init__(self, path: str, track_count: int):
        if track_count < 0:
            raise AnalysisError("negative TCK track count")
        self.path = path
        self.track_count = track_count
        self._events = iter_seed_events(path)
        self._lookahead: SeedRow | None = None
        self._previous_track_index = -1
        self._raw_row_count = 0
        self._accepted_row_count = 0
        self._repeated_rows = 0
        self._trailing_rows = 0
        self._event_digest = hashlib.sha256()
        self._accepted_digest = hashlib.sha256()
        self._coordinate_digest = hashlib.sha256()
        self._finished = False

    def _take(self) -> SeedRow | None:
        try:
            row = next(self._events)
        except StopIteration:
            return None
        if row.track_index < self._previous_track_index:
            raise AnalysisError(
                f"Track_index is not monotone at output-seeds row {row.source_row}"
            )
        if row.track_index > self.track_count:
            raise AnalysisError(
                f"Track_index {row.track_index} exceeds TCK count "
                f"{self.track_count}"
            )
        self._previous_track_index = row.track_index
        event_index = self._raw_row_count
        self._raw_row_count += 1
        self._event_digest.update(
            struct.pack(
                "<qqqddd",
                event_index,
                row.track_index,
                row.seed_index,
                *row.xyz,
            )
        )
        return row

    def next_for_track(self, expected_track_index: int) -> SeedRow:
        if self._finished:
            raise AnalysisError("accepted seed stream is already finished")
        if expected_track_index != self._accepted_row_count:
            raise AnalysisError(
                "accepted seed rows must be requested in TCK order"
            )
        row = self._lookahead if self._lookahead is not None else self._take()
        self._lookahead = None
        if row is None or row.track_index != expected_track_index:
            found = "end of file" if row is None else str(row.track_index)
            raise AnalysisError(
                f"output-seeds lacks accepted Track_index "
                f"{expected_track_index}; found {found}"
            )
        group_count = 1
        accepted = row
        while True:
            candidate = self._take()
            if candidate is None:
                break
            if candidate.track_index != expected_track_index:
                self._lookahead = candidate
                break
            accepted = candidate
            group_count += 1
        self._repeated_rows += group_count - 1
        self._accepted_row_count += 1
        self._accepted_digest.update(
            struct.pack(
                "<qqddd",
                accepted.track_index,
                accepted.seed_index,
                *accepted.xyz,
            )
        )
        self._coordinate_digest.update(
            struct.pack("<qddd", accepted.track_index, *accepted.xyz)
        )
        return accepted

    def finish(self) -> dict[str, object]:
        if self._finished:
            raise AnalysisError("accepted seed stream finish called twice")
        row = self._lookahead if self._lookahead is not None else self._take()
        self._lookahead = None
        while row is not None:
            if row.track_index != self.track_count:
                raise AnalysisError(
                    f"unexpected seed row for Track_index {row.track_index} "
                    f"after {self._accepted_row_count} accepted tracks"
                )
            self._trailing_rows += 1
            row = self._take()
        if self._accepted_row_count != self.track_count:
            raise AnalysisError(
                f"accepted seed count {self._accepted_row_count} differs from "
                f"TCK count {self.track_count}"
            )
        self._finished = True
        return {
            "raw_row_count": self._raw_row_count,
            "accepted_row_count": self._accepted_row_count,
            "discarded_rejected_attempt_rows": (
                self._raw_row_count - self._accepted_row_count
            ),
            "repeated_accepted_index_rows": self._repeated_rows,
            "trailing_rejected_attempt_rows": self._trailing_rows,
            "accepted_seed_ledger_sha256": self._accepted_digest.hexdigest(),
            "seed_coordinate_sha256": self._coordinate_digest.hexdigest(),
            "seed_event_ledger_sha256": self._event_digest.hexdigest(),
        }

    def close(self) -> None:
        self._events.close()

    def __enter__(self) -> "AcceptedSeedStream":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
