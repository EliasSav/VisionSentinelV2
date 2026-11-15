"""The system's history in Tiger Data (TimescaleDB on Tiger Cloud).

What is kept, per camera:
  vs_traffic          one row a minute: road users that appeared (cars, two-wheelers, heavy, pedestrians),
                      how many were in view, visibility, processing speed            -> hypertable
  vs_signals          every signal of the rules (hard brake, collision, person down...) -> hypertable
  vs_incidents        every confirmed incident: score, the AI verdicts (local + Gemini), the volunteers asked
  vs_traffic_hourly   hourly summaries (continuous aggregate, refreshed by TimescaleDB itself, real-time)
  vs_signals_hourly   signals per hour and kind (continuous aggregate)
Raw rows older than `retention_days` are dropped by a TimescaleDB retention policy; the hourly summaries stay.

The dashboard reads it back through /api/history (`history()`): the last 24 hours of traffic at this camera,
the signals by kind, and the incidents of the last 7 days across every camera.

Writing never slows the video: rows go into a queue and a thread writes them in batches. If the database is
unreachable, rows wait in memory (bounded) and are written when it is back.
"""
from __future__ import annotations

import datetime as dt
import queue
import threading
import time
from typing import Callable, Optional

from ..config import TimeSeriesConfig, resolve_source

SCHEMA = [
    # ---- raw time series (hypertables)
    """CREATE TABLE IF NOT EXISTS vs_traffic (
        time timestamptz NOT NULL, camera_id text NOT NULL,
        cars integer, two_wheelers integer, heavy integer, pedestrians integer,
        in_view integer, visibility real, fps real)""",
    """CREATE TABLE IF NOT EXISTS vs_signals (
        time timestamptz NOT NULL, camera_id text NOT NULL, kind text NOT NULL, confidence real,
        x real, y real, incident_id integer, description text)""",
    # ---- incidents: one row each, updated when the AI decides (and when volunteers answer)
    """CREATE TABLE IF NOT EXISTS vs_incidents (
        incident_key text PRIMARY KEY, camera_id text NOT NULL, incident_id integer, live boolean,
        impact_time timestamptz, confirmed_time timestamptz, score real, kinds text[],
        verification text, decided_by text, ai_local text, ai_gemini text, description text,
        folder text, updated_at timestamptz DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS vs_incidents_time ON vs_incidents (impact_time DESC)",
    # community alerts (13 Nov): how many volunteers were asked, how many went, how many arrived
    "ALTER TABLE vs_incidents ADD COLUMN IF NOT EXISTS volunteers_notified integer",
    "ALTER TABLE vs_incidents ADD COLUMN IF NOT EXISTS volunteers_going integer",
    "ALTER TABLE vs_incidents ADD COLUMN IF NOT EXISTS volunteers_arrived integer",
    # safety (14 Nov): who was called and why - help / trained: <reasons> / hold: <reasons> / stopped: <reasons>
    "ALTER TABLE vs_incidents ADD COLUMN IF NOT EXISTS volunteer_policy text",
]
HYPERTABLES = ["vs_traffic", "vs_signals"]
AGGREGATES = [
    """CREATE MATERIALIZED VIEW IF NOT EXISTS vs_traffic_hourly
       WITH (timescaledb.continuous, timescaledb.materialized_only = false) AS
       SELECT time_bucket(INTERVAL '1 hour', time) AS bucket, camera_id,
              sum(cars) AS cars, sum(two_wheelers) AS two_wheelers, sum(heavy) AS heavy,
              sum(pedestrians) AS pedestrians, max(in_view) AS peak_in_view, avg(visibility) AS visibility,
              count(*) AS samples
       FROM vs_traffic GROUP BY bucket, camera_id WITH NO DATA""",
    """CREATE MATERIALIZED VIEW IF NOT EXISTS vs_signals_hourly
       WITH (timescaledb.continuous, timescaledb.materialized_only = false) AS
       SELECT time_bucket(INTERVAL '1 hour', time) AS bucket, camera_id, kind, count(*) AS n
       FROM vs_signals GROUP BY bucket, camera_id, kind WITH NO DATA""",
    """SELECT add_continuous_aggregate_policy('vs_traffic_hourly', start_offset => INTERVAL '3 days',
       end_offset => INTERVAL '1 hour', schedule_interval => INTERVAL '10 minutes', if_not_exists => TRUE)""",
    """SELECT add_continuous_aggregate_policy('vs_signals_hourly', start_offset => INTERVAL '3 days',
       end_offset => INTERVAL '1 hour', schedule_interval => INTERVAL '10 minutes', if_not_exists => TRUE)""",
]

INSERT = {
    "traffic": "INSERT INTO vs_traffic (time, camera_id, cars, two_wheelers, heavy, pedestrians, in_view, "
               "visibility, fps) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
    "signal": "INSERT INTO vs_signals (time, camera_id, kind, confidence, x, y, incident_id, description) "
              "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
    "incident": "INSERT INTO vs_incidents (incident_key, camera_id, incident_id, live, impact_time, confirmed_time, "
                "score, kinds) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (incident_key) DO UPDATE SET "
                "score = EXCLUDED.score, kinds = EXCLUDED.kinds, confirmed_time = EXCLUDED.confirmed_time, "
                "updated_at = now()",
    "verdict": "UPDATE vs_incidents SET verification = %s, decided_by = %s, ai_local = %s, ai_gemini = %s, "
               "description = %s, folder = %s, updated_at = now() WHERE incident_key = %s",
    "volunteers": "UPDATE vs_incidents SET volunteers_notified = %s, volunteers_going = %s, volunteers_arrived = %s, "
                  "updated_at = now() WHERE incident_key = %s",
    "policy": "UPDATE vs_incidents SET volunteer_policy = %s, updated_at = now() WHERE incident_key = %s",
}
ORDER = ["traffic", "signal", "incident", "verdict", "volunteers", "policy"]  # an incident row exists before its verdict

GROUPS = {"car": "cars", "truck": "heavy", "bus": "heavy", "tram": "heavy", "train": "heavy",
          "motorcycle": "two_wheelers", "bicycle": "two_wheelers", "person": "pedestrians"}


def _driver_connect() -> Callable:
    """psycopg 3 if installed, else psycopg2 (same SQL, same %s placeholders)."""
    try:
        import psycopg  # type: ignore

        return lambda url: psycopg.connect(url, autocommit=True, connect_timeout=10)
    except ImportError:
        import psycopg2  # type: ignore

        def connect(url):
            c = psycopg2.connect(url, connect_timeout=10)
            c.autocommit = True
            return c
        return connect


def _said(op: Optional[dict]) -> Optional[str]:
    if not op:
        return None
    r = op.get("result") or {}
    if op.get("status") == "unverified":
        return f"unavailable ({op.get('model', '')})"
    conf = r.get("confidence")
    return f"{r.get('accident', '?')}" + (f" {conf:.2f}" if isinstance(conf, (int, float)) else "") + \
        f" ({op.get('model', '')})"


class TimescaleStore:
    def __init__(self, cfg: TimeSeriesConfig, url: str, camera_id: str, time0: float, live: bool,
                 connect: Optional[Callable] = None):
        self.cfg = cfg
        self.url = url
        self.camera_id = camera_id
        self.time0 = time0  # wall-clock time of video t=0 (live: the stream start; clips: when playback began)
        self.live = live
        self._connect = connect or _driver_connect()
        self.q: "queue.Queue[tuple[str, tuple]]" = queue.Queue(maxsize=50000)
        self.pending: list[tuple[str, tuple]] = []  # rows that failed to write, retried first
        self.written = 0
        self.dropped = 0
        self.error = ""
        self.connected = False
        self.schema_notes: list[str] = []
        self._conn = None
        self._lock = threading.Lock()  # one connection, used by the writer and by history()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._next_sample = 0.0
        self._last_sample: Optional[float] = None
        self._last_obs: Optional[tuple] = None
        self.sample_s = cfg.sample_s if live else min(cfg.sample_s, 10.0)
        self._seen: dict[int, float] = {}  # track id -> first seen ts (for "road users that appeared")
        self._group: dict[int, str] = {}
        self.run_key = time.strftime("%Y%m%d-%H%M%S", time.localtime(time0))  # incidents: unique across runs

    @classmethod
    def from_settings(cls, cfg: TimeSeriesConfig, camera_id: str, time0: float, live: bool,
                      connect: Optional[Callable] = None) -> Optional["TimescaleStore"]:
        """None when switched off, without a connection string, or without a PostgreSQL driver."""
        if not cfg.enabled:
            return None
        try:
            url = resolve_source(cfg.url) if cfg.url.startswith("env:") else cfg.url
        except ValueError:
            return None
        if not url:
            return None
        if connect is None:
            try:
                connect = _driver_connect()
            except ImportError:
                print("[VisionSentinel] TIGER_DATABASE_URL is set but no PostgreSQL driver is installed: "
                      "pip install -r requirements-cloud.txt")
                return None
        return cls(cfg, url, camera_id, time0, live, connect)

    # ------------------------------------------------------------------ the video loop (fast, never blocks)
    def _when(self, ts: float) -> dt.datetime:
        return dt.datetime.fromtimestamp(self.time0 + ts, tz=dt.timezone.utc)

    def _put(self, kind: str, row: tuple) -> None:
        try:
            self.q.put_nowait((kind, row))
        except queue.Full:
            self.dropped += 1

    def observe(self, tracks, ts: float, in_view: int, visibility: float, fps: float) -> None:
        """Called every frame with the confirmed tracks; writes one traffic row every `sample_s` seconds
        (10 s at most for a test clip, which is often shorter than a minute)."""
        for t in tracks:
            g = GROUPS.get(getattr(t, "label", ""))
            if g is None:
                continue
            self._seen.setdefault(t.id, ts)
            self._group[t.id] = g  # a label can settle later (person -> bicycle)
        self._last_obs = (ts, in_view, visibility, fps)
        if self._last_sample is None:  # the first frame starts the clock
            self._last_sample = ts - 1e-6
            self._next_sample = ts + self.sample_s
            return
        if ts >= self._next_sample:
            self._traffic_row(ts, in_view, visibility, fps)

    def _traffic_row(self, ts: float, in_view: int, visibility: float, fps: float) -> None:
        counts = {"cars": 0, "two_wheelers": 0, "heavy": 0, "pedestrians": 0}
        for tid, first in list(self._seen.items()):
            if self._last_sample < first <= ts:  # appeared since the last row
                counts[self._group[tid]] += 1
            elif first < ts - 3600:  # forget long gone tracks
                self._seen.pop(tid, None)
                self._group.pop(tid, None)
        self._put("traffic", (self._when(ts), self.camera_id, counts["cars"], counts["two_wheelers"],
                              counts["heavy"], counts["pedestrians"], int(in_view), float(visibility), float(fps)))
        self._last_sample = ts
        self._next_sample = ts + self.sample_s

    def on_event(self, e: dict) -> None:
        t = e.get("type")
        if t == "signal":
            loc = e.get("location") or [None, None]
            self._put("signal", (self._when(e["ts"]), self.camera_id, e["kind"], float(e.get("confidence", 0)),
                                 loc[0], loc[1], e.get("incident_id"), str(e.get("description", ""))[:500]))
        elif t == "incident.confirmed":
            i = e["incident"]
            conf = i.get("confirmed_ts")
            self._put("incident", (self._key(i["id"]), self.camera_id, i["id"], self.live,
                                   self._when(i["impact_ts"]), self._when(conf) if conf is not None else None,
                                   float(i.get("score", 0)), list(i.get("kinds") or [])))
        elif t == "incident.verified":
            ops = {o.get("by"): o for o in e.get("opinions") or []}
            local = ops.get("local") or {"status": e.get("status"), "model": e.get("model"), "result": e.get("result")}
            self._put("verdict", (e.get("status"), e.get("decided_by") or "local", _said(local),
                                  _said(ops.get("gemini")), str(e.get("description") or "")[:1000],
                                  e.get("folder"), self._key(e["incident_id"])))
        if t in ("community.alerted", "community.response") and e.get("counts"):
            c = e["counts"]
            self._put("volunteers", (int(c.get("notified", 0)), int(c.get("going", 0)), int(c.get("arrived", 0)),
                                     self._key(e["incident_id"])))
        if t == "community.alerted" and e.get("level"):
            why = (e.get("safety") or {}).get("reasons_text") or ""
            self._put("policy", (f"{e['level']}: {why}" if why else e["level"], self._key(e["incident_id"])))
        elif t == "community.stopped":
            self._put("policy", (f"stopped: {e.get('reasons_text') or ''}", self._key(e["incident_id"])))

    def _key(self, iid: int) -> str:
        return f"{self.camera_id}_{self.run_key}_{iid}"

    # ------------------------------------------------------------------ the writer thread
    def start(self) -> "TimescaleStore":
        self._thread = threading.Thread(target=self._loop, name="timescale", daemon=True)
        self._thread.start()
        return self

    def close(self, wait_s: float = 5.0) -> None:
        # the last, partial interval (the end of a clip) is a row too, if it lasted a few seconds
        if self._last_obs is not None and self._last_sample is not None and self._last_obs[0] - self._last_sample >= 2.0:
            self._traffic_row(*self._last_obs)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=wait_s)
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._conn = None

    def _loop(self) -> None:
        backoff = 2.0
        while True:
            stopping = self._stop.wait(self.cfg.flush_s)
            try:
                self.flush()
                backoff = 2.0
            except Exception as e:  # noqa: BLE001 - the database comes back; the rows wait
                self.error = f"{type(e).__name__}: {e}"[:200]
                self.connected = False
                with self._lock:
                    self._conn = None
                if not stopping:
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 60.0)
            if stopping:
                return

    def _connection(self):
        if self._conn is None:
            self._conn = self._connect(self.url)
            self._ensure_schema(self._conn)
            self.connected, self.error = True, ""
        return self._conn

    def _ensure_schema(self, conn) -> None:
        cur = conn.cursor()
        for sql in SCHEMA:
            cur.execute(sql)
        for table in HYPERTABLES:
            try:
                cur.execute(f"SELECT create_hypertable('{table}', by_range('time', INTERVAL '1 day'), "
                            f"if_not_exists => TRUE)")
            except Exception:  # noqa: BLE001 - TimescaleDB older than 2.13: the classic form
                cur.execute(f"SELECT create_hypertable('{table}', 'time', chunk_time_interval => INTERVAL '1 day', "
                            f"if_not_exists => TRUE)")
        extras = AGGREGATES + [f"SELECT add_retention_policy('{t}', INTERVAL '{int(self.cfg.retention_days)} days', "
                               f"if_not_exists => TRUE)" for t in HYPERTABLES]
        for sql in extras:  # summaries and retention are nice to have: a failure does not stop the writing
            try:
                cur.execute(sql)
            except Exception as e:  # noqa: BLE001
                self.schema_notes.append(f"{sql.split()[0]} ...: {type(e).__name__}: {str(e)[:120]}")
        cur.close()

    def flush(self) -> int:
        """Writes everything queued so far, in batches by kind. Raises if the database is unreachable."""
        rows = self.pending
        self.pending = []
        while True:
            try:
                rows.append(self.q.get_nowait())
            except queue.Empty:
                break
        if not rows:
            if self._conn is None:  # connect early, so the dashboard shows the state and the history works
                with self._lock:
                    self._connection()
            return 0
        try:
            with self._lock:
                cur = self._connection().cursor()
                for kind in ORDER:
                    batch = [r for k, r in rows if k == kind]
                    if batch:
                        cur.executemany(INSERT[kind], batch)
                cur.close()
        except Exception:
            self.pending = rows[-20000:]  # kept for the next try (oldest dropped beyond that)
            self.dropped += max(0, len(rows) - 20000)
            raise
        self.written += len(rows)
        return len(rows)

    # ------------------------------------------------------------------ reading back (the dashboard)
    def status(self) -> str:
        if self.connected:
            return f"Tiger Data · {self.written} rows written" + (f" · {len(self.pending)} waiting" if self.pending else "")
        return "Tiger Data · connecting" + (f" ({self.error})" if self.error else "")

    def history(self, hours: int = 24) -> dict:
        """Traffic per hour at this camera, signals by kind, incidents of the last 7 days (all cameras)."""
        out: dict = {"source": "Tiger Data (TimescaleDB)", "camera_id": self.camera_id, "hours": hours,
                     "status": self.status(), "traffic": [], "signals": [], "incidents": {}, "incidents_live": 0,
                     "incidents_clips": 0, "recent": []}
        try:
            with self._lock:
                cur = self._connection().cursor()
                cur.execute("SELECT bucket, cars, two_wheelers, heavy, pedestrians, peak_in_view, visibility "
                            "FROM vs_traffic_hourly WHERE camera_id = %s AND bucket > now() - %s * INTERVAL '1 hour' "
                            "ORDER BY bucket", (self.camera_id, hours))
                out["traffic"] = [{"t": _iso(b), "cars": _i(c), "two_wheelers": _i(tw), "heavy": _i(h),
                                   "pedestrians": _i(p), "peak": _i(pk), "visibility": _f(v)}
                                  for b, c, tw, h, p, pk, v in cur.fetchall()]
                cur.execute("SELECT kind, sum(n) FROM vs_signals_hourly WHERE camera_id = %s "
                            "AND bucket > now() - %s * INTERVAL '1 hour' GROUP BY kind ORDER BY 2 DESC",
                            (self.camera_id, hours))
                out["signals"] = [{"kind": k, "n": _i(n)} for k, n in cur.fetchall()]
                cur.execute("SELECT coalesce(live, false), coalesce(verification, 'pending'), count(*) FROM vs_incidents "
                            "WHERE impact_time > now() - INTERVAL '7 days' GROUP BY 1, 2")
                rows = cur.fetchall()
                out["incidents"] = {}
                for live, v, n in rows:
                    out["incidents"][v] = out["incidents"].get(v, 0) + _i(n)
                # live cameras vs test clips replayed (the cloud demo loop and the laptop tests write here too)
                out["incidents_live"] = sum(_i(n) for live, _, n in rows if live)
                out["incidents_clips"] = sum(_i(n) for live, _, n in rows if not live)
                cur.execute("SELECT camera_id, impact_time, verification, decided_by, description "
                            "FROM vs_incidents ORDER BY impact_time DESC NULLS LAST LIMIT 8")
                out["recent"] = [{"camera_id": c, "t": _iso(t), "verification": v, "decided_by": d,
                                  "description": desc} for c, t, v, d, desc in cur.fetchall()]
                cur.close()
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"[:200]
        return out


def _iso(t) -> Optional[str]:
    return t.isoformat() if hasattr(t, "isoformat") else (str(t) if t is not None else None)


def _i(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _f(v) -> Optional[float]:
    try:
        return round(float(v), 3) if v is not None else None
    except (TypeError, ValueError):
        return None
