"""Validate pre-receipt Reflection files one array record at a time."""
from contextlib import contextmanager, closing
from decimal import Decimal
from pathlib import Path
import json
import math
import sqlite3
import tempfile

from ijson import JSONError
from ijson.backends import python as parser


class _Rows(list):
    """Read-only sequence for the contract's list type checks and iteration."""
    def __init__(self, conn, group):
        self.conn, self.group, self.count = conn, group, 0

    def __len__(self):
        return self.count

    def __iter__(self):
        for row, in self.conn.execute(
            "SELECT data FROM rows WHERE group_id=? ORDER BY ordinal", (self.group,)
        ):
            yield json.loads(row)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        row = self.conn.execute("SELECT data FROM rows WHERE group_id=? AND ordinal=?",
                                (self.group, index)).fetchone()
        if row is None:
            raise IndexError(index)
        return json.loads(row[0])


@contextmanager
def reflection_view(path):
    with tempfile.TemporaryDirectory(prefix="simulation-reflection-") as folder, closing(
        sqlite3.connect(str(Path(folder) / "rows.db"))
    ) as conn, path.open("rb") as handle:
        conn.execute("PRAGMA cache_size=-2048")
        conn.execute("CREATE TABLE rows(group_id,ordinal,data,PRIMARY KEY(group_id,ordinal)) WITHOUT ROWID")
        group = 0
        events = iter(parser.basic_parse(handle))

        def read(first, spill):
            nonlocal group
            event, value = first
            if event == "start_map":
                obj = {}
                for event, name in events:
                    if event == "end_map":
                        return obj
                    obj[name] = read(next(events), spill)
            elif event == "start_array":
                group += 1
                values = _Rows(conn, group) if spill else []
                for child in events:
                    if child[0] == "end_array":
                        return values
                    item = read(child, False)
                    if spill:
                        conn.execute("INSERT INTO rows VALUES(?,?,?)", (values.group, values.count,
                                     json.dumps(item, ensure_ascii=True, allow_nan=False)))
                        values.count += 1
                    else:
                        values.append(item)
            elif isinstance(value, Decimal):
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("Reflection contains a non-finite number")
                return number
            else:
                return value
            raise ValueError("Incomplete Reflection file")

        try:
            result = read(next(events), True)
            if next(events, None) is not None or not isinstance(result, dict):
                raise ValueError("Expected a Reflection object")
        except (JSONError, StopIteration) as exc:
            raise ValueError("Invalid Reflection file") from exc
        yield result

