"""History in Tiger Data (TimescaleDB): the schema, what gets written, surviving an outage, reading it back.
A fake connection stands in for the database (no network, no driver needed)."""
import datetime as dt
import time
from types import SimpleNamespace

from visionsentinel.config import TimeSeriesConfig
from visionsentinel.server.hub import LiveHub
from visionsentinel.storage.timescale import TimescaleStore


class FakeCursor:
    def __init__(self, db):
        self.db = db
        self.rows = []

    def execute(self, sql, params=None):
        if self.db.down:
            raise ConnectionError("the database is unreachable")
        if "add_continuous_aggregate_policy" in sql and self.db.no_policies:
            raise RuntimeError("function add_continuous_aggregate_policy does not exist")
        self.db.executed.append((" ".join(sql.split()), params))
        self.rows = []
        for prefix, rows in self.db.answers.items():
            if prefix in sql:
                self.rows = rows

    def executemany(self, sql, seq):
        if self.db.down:
            raise ConnectionError("the database is unreachable")
        self.db.batches.append((" ".join(sql.split()), list(seq)))

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class FakeDB:
    def __init__(self):
        self.executed, self.batches, self.connects = [], [], 0
        self.down = False
        self.no_policies = False
        self.answers = {}

    def connect(self, url):
        if self.down:
            raise ConnectionError("could not connect")
        self.connects += 1
        return SimpleNamespace(cursor=lambda: FakeCursor(self), close=lambda: None)

    def rows(self, table):
        return [r for sql, batch in self.batches if f"INTO {table}" in sql or f"UPDATE {table}" in sql for r in batch]


def track(tid, label):
    return SimpleNamespace(id=tid, label=label)


def store(db, **kw):
    cfg = TimeSeriesConfig(url="postgres://fake", sample_s=60.0, flush_s=0.05, **kw)
    return TimescaleStore(cfg, "postgres://fake", "giroc_cam04", time0=1_794_570_000.0, live=True, connect=db.connect)


def test_schema_hypertables_aggregates_and_retention():
    db = FakeDB()
    s = store(db)
    s.flush()  # nothing queued: it connects and prepares the schema
    sql = " ".join(q for q, _ in db.executed)
    assert "CREATE TABLE IF NOT EXISTS vs_traffic" in sql and "CREATE TABLE IF NOT EXISTS vs_incidents" in sql
    assert "create_hypertable('vs_traffic', by_range('time'" in sql and "create_hypertable('vs_signals'" in sql
    assert "timescaledb.continuous" in sql and "time_bucket(INTERVAL '1 hour', time)" in sql
    assert "add_continuous_aggregate_policy('vs_traffic_hourly'" in sql
    assert "add_retention_policy('vs_traffic', INTERVAL '90 days'" in sql
    assert s.connected and not s.schema_notes


def test_a_missing_timescale_feature_does_not_stop_the_writing():
    db = FakeDB()
    db.no_policies = True
    s = store(db)
    s.on_event({"type": "signal", "ts": 3.0, "kind": "HARD_BRAKE", "confidence": 0.7, "location": [10, 20],
                "description": "car #3 braked hard"})
    assert s.flush() == 1 and len(db.rows("vs_signals")) == 1
    assert len(s.schema_notes) == 2 and all("does not exist" in n for n in s.schema_notes)  # noted, not fatal


def test_traffic_rows_count_the_road_users_that_appeared():
    db = FakeDB()
    s = store(db)
    s.observe([track(1, "car")], 0.0, 1, 0.9, 25.0)  # starts the clock
    s.observe([track(1, "car"), track(2, "bicycle"), track(3, "person")], 30.0, 3, 0.9, 25.0)
    s.observe([track(2, "bicycle"), track(4, "truck")], 59.0, 2, 0.8, 24.0)
    s.observe([track(4, "truck"), track(5, "car")], 60.5, 2, 0.8, 24.0)  # one minute: a row
    s.observe([track(5, "car"), track(6, "car")], 125.0, 2, 0.7, 24.0)  # the next minute: only the new car
    s.flush()
    rows = db.rows("vs_traffic")
    assert len(rows) == 2
    t, cam, cars, two, heavy, ped, in_view, vis, fps = rows[0]
    assert cam == "giroc_cam04" and (cars, two, heavy, ped) == (2, 1, 1, 1) and in_view == 2
    assert t == dt.datetime.fromtimestamp(1_794_570_000.0 + 60.5, tz=dt.timezone.utc)
    assert rows[1][2:6] == (1, 0, 0, 0)


def test_a_short_clip_still_leaves_traffic_rows():
    db = FakeDB()
    cfg = TimeSeriesConfig(url="postgres://fake", sample_s=60.0, flush_s=0.05)
    s = TimescaleStore(cfg, "postgres://fake", "bikecrash", time0=1_794_570_000.0, live=False, connect=db.connect)
    s.start()
    for i in range(0, 271):  # a 27 s clip at 10 fps: rows every 10 s, then the last 7 s when it ends
        s.observe([track(1, "car"), track(2 + i // 100, "bicycle")], i / 10, 2, 0.9, 10.0)
    s.close()
    rows = db.rows("vs_traffic")
    assert len(rows) == 3 and rows[0][2:4] == (1, 2)  # bicycle 3 appears exactly at t=10 s, the first row
    assert sum(r[3] for r in rows) == 3  # the bicycles 2, 3, 4, each counted once


def test_incident_lifecycle_rows():
    db = FakeDB()
    s = store(db)
    inc = {"id": 7, "impact_ts": 11.3, "confirmed_ts": 14.3, "score": 0.94, "kinds": ["COLLISION", "STOPPED_ABRUPT"]}
    s.on_event({"type": "incident.confirmed", "ts": 14.3, "incident": inc})
    s.on_event({"type": "incident.verified", "ts": 22.3, "incident_id": 7, "status": "verified",
                "decided_by": "gemini", "description": "A white car hit a red car.", "folder": "/x/y",
                "opinions": [{"by": "local", "status": "needs_review", "model": "qwen3-vl:4b-instruct",
                              "result": {"accident": "uncertain", "confidence": 0.5}},
                             {"by": "gemini", "status": "verified", "model": "gemini-3.8-flash",
                              "result": {"accident": "yes", "confidence": 0.9}}]})
    s.on_event({"type": "community.alerted", "ts": 23.0, "incident_id": 7,
                "counts": {"notified": 4, "going": 0, "arrived": 0, "declined": 0}})
    s.flush()
    order = [sql.split()[0] + " " + sql.split()[1 if sql.startswith("UPDATE") else 2] for sql, _ in db.batches]
    assert order == ["INSERT vs_incidents", "UPDATE vs_incidents", "UPDATE vs_incidents"]  # the row exists first
    key = db.rows("vs_incidents")[0][0]
    assert key.startswith("giroc_cam04_") and key.endswith("_7")
    verdict = db.batches[1][1][0]
    assert verdict[:4] == ("verified", "gemini", "uncertain 0.50 (qwen3-vl:4b-instruct)", "yes 0.90 (gemini-3.8-flash)")
    assert db.batches[2][1][0] == (4, 0, 0, key)  # volunteers notified / going / arrived


def test_rows_wait_while_the_database_is_down():
    db = FakeDB()
    s = store(db).start()
    try:
        db.down = True
        for i in range(5):
            s.on_event({"type": "signal", "ts": float(i), "kind": "COLLISION", "confidence": 0.8,
                        "location": [1, 2], "description": "contact"})
        time.sleep(0.4)
        assert not s.connected and "unreachable" in s.error or "connect" in s.error
        assert not db.rows("vs_signals")
        db.down = False  # back: everything is written, nothing lost
        end = time.time() + 10
        while time.time() < end and len(db.rows("vs_signals")) < 5:
            time.sleep(0.1)
        assert len(db.rows("vs_signals")) == 5 and s.connected
    finally:
        s.close()


def test_history_for_the_dashboard():
    db = FakeDB()
    now = dt.datetime(2026, 11, 13, 14, tzinfo=dt.timezone.utc)
    db.answers = {
        "FROM vs_traffic_hourly": [(now, 120, 14, 9, 30, 11, 0.91)],
        "FROM vs_signals_hourly": [("HARD_BRAKE", 12), ("COLLISION", 2)],
        "count(*) FROM vs_incidents": [(True, "verified", 2), (False, "verified", 1), (True, "needs_review", 2)],
        "FROM vs_incidents ORDER BY": [("giroc_cam04", now, "verified", "gemini", "A white car hit a red car.")],
    }
    s = store(db)
    s.flush()
    h = s.history()
    assert h["traffic"][0]["cars"] == 120 and h["traffic"][0]["t"].startswith("2026-11-13T14")
    assert h["signals"][0] == {"kind": "HARD_BRAKE", "n": 12}
    assert h["incidents"] == {"verified": 3, "needs_review": 2}
    assert h["incidents_live"] == 4 and h["incidents_clips"] == 1
    assert h["recent"][0]["decided_by"] == "gemini" and "error" not in h

    hub = LiveHub({"id": "giroc_cam04", "name": "Giroc"})
    assert "error" in hub.history()  # no database configured
    hub.history_provider = s.history
    assert hub.history()["incidents"]["verified"] == 3


def test_no_url_or_switched_off_means_no_store():
    cfg = TimeSeriesConfig(url="env:VS_TEST_NO_SUCH_DATABASE")
    assert TimescaleStore.from_settings(cfg, "c", 0.0, False, connect=FakeDB().connect) is None
    assert TimescaleStore.from_settings(TimeSeriesConfig(enabled=False, url="postgres://x"), "c", 0.0, False,
                                        connect=FakeDB().connect) is None
    assert TimescaleStore.from_settings(TimeSeriesConfig(url="postgres://x"), "c", 0.0, False,
                                        connect=FakeDB().connect) is not None
