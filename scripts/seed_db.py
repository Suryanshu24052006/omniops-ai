"""Create data/analytics.db with SYNTHETIC, seeded demo data (deterministic).

    python -m scripts.seed_db
"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta

from common.settings import get_settings

DDL = """
DROP TABLE IF EXISTS inspections;
DROP TABLE IF EXISTS maintenance_events;
DROP TABLE IF EXISTS lines;
CREATE TABLE lines (line_id INTEGER PRIMARY KEY, name TEXT NOT NULL, plant TEXT NOT NULL);
CREATE TABLE inspections (
  id INTEGER PRIMARY KEY, line_id INTEGER NOT NULL REFERENCES lines(line_id),
  ts TEXT NOT NULL, coil_id TEXT NOT NULL, defect_label TEXT NOT NULL,
  confidence REAL NOT NULL, severity TEXT NOT NULL CHECK (severity IN ('minor','major','critical')));
CREATE TABLE maintenance_events (
  id INTEGER PRIMARY KEY, line_id INTEGER NOT NULL REFERENCES lines(line_id),
  ts TEXT NOT NULL, action TEXT NOT NULL, downtime_min INTEGER NOT NULL);
CREATE INDEX ix_insp_line_ts ON inspections(line_id, ts);
"""


def main() -> None:
    s = get_settings()
    rng = random.Random(7)
    s.analytics_db.parent.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 9, 1)
    with sqlite3.connect(s.analytics_db) as conn:
        conn.executescript(DDL)
        conn.executemany("INSERT INTO lines VALUES (?,?,?)",
                         [(1, "HSM-1", "Plant A"), (2, "HSM-2", "Plant A"), (3, "CRM-1", "Plant B")])
        weights = [0.10, 0.15, 0.15, 0.15, 0.25, 0.20]
        insp = []
        for i in range(3000):
            label = rng.choices(s.labels, weights)[0]
            sev = rng.choices(["minor", "major", "critical"], [0.7, 0.25, 0.05])[0]
            ts = start + timedelta(minutes=rng.randint(0, 90 * 24 * 60))
            insp.append((i + 1, rng.randint(1, 3), ts.isoformat(timespec="minutes"), f"C{100000 + i}",
                         label, round(rng.uniform(0.35, 0.99), 3), sev))
        conn.executemany("INSERT INTO inspections VALUES (?,?,?,?,?,?,?)", insp)
        actions = ["work roll change", "descaler nozzle replacement", "table roll bearing replacement",
                   "camera calibration", "coolant header cleaning"]
        maint = [(i + 1, rng.randint(1, 3),
                  (start + timedelta(hours=rng.randint(0, 90 * 24))).isoformat(timespec="minutes"),
                  rng.choice(actions), rng.randint(15, 240)) for i in range(400)]
        conn.executemany("INSERT INTO maintenance_events VALUES (?,?,?,?,?)", maint)
    print(f"seeded {s.analytics_db}")


if __name__ == "__main__":
    main()
