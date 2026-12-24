"""SQLite storage and demo data."""
import json
import os
import random
import sqlite3
import time

from spots import build_spots

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "parking.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS spots (
    id TEXT PRIMARY KEY, zone TEXT, kind TEXT, type TEXT, pts TEXT);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, name TEXT, role TEXT, plate TEXT UNIQUE, disabled INTEGER DEFAULT 0,
    balance REAL DEFAULT 20);
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER, plate TEXT, spot_id TEXT,
    created_by TEXT,          -- app | guard | admin (an invited guest) | history (simulated past bookings)
    status TEXT,              -- promise | hold | parked | done | cancelled | expired | released | failed
    created_at REAL, eta_at REAL, base_rate REAL,   -- created_at: start of the paid hold
    arrived_at REAL, left_at REAL,
    hold_cost REAL DEFAULT 0, park_cost REAL DEFAULT 0,
    guest_name TEXT, free INTEGER DEFAULT 0,
    role TEXT,                -- driver's role at booking time (student, staff, vip, guest)
    kind TEXT DEFAULT 'now',  -- now: a spot from this moment | promise: a spot at the arrival time
    promised_at REAL,         -- when the promise was given
    p_accept REAL,            -- chance of a spot when the promise was given
    risk REAL,                -- latest chance (the promise is watched until it gets a spot)
    locked_rate REAL,         -- parking price of the arrival hour, fixed by the promise
    converted_at REAL,        -- when the promise got its spot and became a hold
    compensation REAL DEFAULT 0,
    leave_at REAL,            -- departure time the driver declared (optional)
    released_at REAL,         -- a late no-show's spot handed to a waiting promise
    asked_at REAL,            -- when a late driver was asked "are you still coming?" (NULL: not asked, or answered)
    reports INTEGER DEFAULT 0, moved_from TEXT, moved_at REAL,      -- "somebody stands on my spot" (disputes.py)
    paid REAL DEFAULT 0, paid_at REAL,       -- confirmed payments for parking (table payments has every one of them)
    quote REAL, quote_at REAL,               -- the amount last told to the driver at the exit, and when
    held_before REAL DEFAULT 0,              -- minutes held just before by bookings without an arrival: the price goes on from there
    cash_chosen INTEGER DEFAULT 0,           -- the balance is too small and the driver said "I will pay in cash"
    sim_leave REAL);          -- "live yard" simulation only: when this anonymous car really leaves (hidden from the models)
CREATE TABLE IF NOT EXISTS cars (        -- a driver's other cars; users.plate is the one they drive now
    plate TEXT PRIMARY KEY, user_id INTEGER);
CREATE TABLE IF NOT EXISTS cases (       -- a spot taken by a car nobody recognised: the guard looks for it
    booking_id INTEGER PRIMARY KEY, spot_id TEXT, since REAL, seen TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS calls (       -- a driver called the guard: "the barrier does not open" (closed_at: dealt with)
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, user_id INTEGER, text TEXT DEFAULT '', closed_at REAL);
CREATE TABLE IF NOT EXISTS payments (    -- one row per confirmed payment: from the app balance, or cash taken by the guard
    id INTEGER PRIMARY KEY AUTOINCREMENT, booking_id INTEGER, plate TEXT, ts REAL, amount REAL, method TEXT);
CREATE TABLE IF NOT EXISTS phrases (     -- sentences the assistant learned from a tap (no driver is stored)
    text TEXT PRIMARY KEY, intent TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS tariffs (
    id INTEGER PRIMARY KEY, start_h INTEGER, end_h INTEGER, price REAL, label TEXT,
    manual INTEGER DEFAULT 0);               -- 1: typed in by the administrator, dynamic pricing leaves these hours alone
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS prices (      -- hourly prices chosen by ML + Optimization
    day TEXT, hour INTEGER, base REAL, price REAL,
    forecast REAL, low INTEGER, high INTEGER,    -- cars in the yard: expected, and the band for 8 days of 10
    demand REAL,                                 -- cars that would stand here if the yard were endless
    PRIMARY KEY (day, hour));
CREATE TABLE IF NOT EXISTS refused (     -- cars for which there was no spot at the time they wanted (hidden demand)
    day TEXT, plate TEXT, hour INTEGER, PRIMARY KEY (day, plate));
CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT);
"""

SCHEMA_VERSION = 11   # bump when the schema or demo users change: the demo database is rebuilt

DEMO_USERS = [  # fictional demo drivers; plates match the toy cars; balance in GEL (simulated)
    (1, "ჟიური N1", "student", "AA-001-AA", 0, 10.0),
    (2, "ჟიური N2", "student", "BB-002-BB", 0, 10.0),
    (3, "ჟიური N3", "staff", "CC-003-CC", 0, 10.0),
    (4, "ანა", "student", "DD-004-DD", 1, 20.0),
    (5, "რექტორატი", "vip", "VV-100-VV", 0, 0.0),
    (6, "ლუკა", "student", "LL-006-LL", 0, 1.0),
    # after "prepare demo" Luka is topped up (he holds a spot and is late), so the
    # "balance too low" rule is shown with Mariam, who keeps 1 GEL and has no booking
    (7, "მარიამი", "student", "MM-007-MM", 0, 1.0),
]
TARIFFS = [(1, 8, 10, 1.5, "morning"), (2, 10, 14, 2.0, "peak"),
           (3, 14, 17, 1.5, "afternoon"), (4, 17, 22, 1.0, "evening"),
           (5, 22, 8, 0.5, "night")]


def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def log(conn, ts, kind, **data):
    conn.execute("INSERT INTO events (ts, kind, data) VALUES (?,?,?)",
                 (ts, kind, json.dumps(data, ensure_ascii=False)))


def reset(conn, now, seed_live=True):
    """Drop everything and load the demo state: about half the lot is busy
    (seed_live=False: an empty yard, for "prepare demo" to fill in its own way)."""
    conn.executescript("DROP TABLE IF EXISTS spots; DROP TABLE IF EXISTS users;"
                       "DROP TABLE IF EXISTS bookings; DROP TABLE IF EXISTS tariffs;"
                       "DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS occupancy;"
                       "DROP TABLE IF EXISTS visits; DROP TABLE IF EXISTS attempts;"
                       "DROP TABLE IF EXISTS refused; DROP TABLE IF EXISTS prices; DROP TABLE IF EXISTS settings; DROP TABLE IF EXISTS cases;"
                       "DROP TABLE IF EXISTS phrases; DROP TABLE IF EXISTS payments; DROP TABLE IF EXISTS calls; DROP TABLE IF EXISTS cars;")
    conn.executescript(SCHEMA)
    for s in build_spots():
        conn.execute("INSERT INTO spots VALUES (?,?,?,?,?)",
                     (s["id"], s["zone"], s["kind"], s["type"], json.dumps(s["pts"])))
    conn.executemany("INSERT INTO users VALUES (?,?,?,?,?,?)", DEMO_USERS)
    conn.executemany("INSERT INTO tariffs (id, start_h, end_h, price, label) VALUES (?,?,?,?,?)", TARIFFS)

    rnd = random.Random(7)
    regular = [r["id"] for r in conn.execute("SELECT id FROM spots WHERE type='regular'")]
    busy = rnd.sample(regular, 18) if seed_live else []
    for i, spot in enumerate(busy):
        plate = f"{rnd.choice('ABGKLMNTX')}{rnd.choice('ABGKLMNTX')}-{rnd.randint(100, 999)}-{rnd.choice('ABGKLMNTX')}{rnd.choice('ABGKLMNTX')}"
        arrived = now - rnd.randint(10, 150) * 60
        conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at,"
                     " base_rate, arrived_at, role) VALUES (?,?,?,?,?,?,?,?)",
                     (plate, spot, "app", "parked", arrived - 600, 0.9, arrived, rnd.choice(["student"] * 4 + ["staff"])))
    for spot in (rnd.sample([s for s in regular if s not in busy], 2) if seed_live else []):
        plate = f"GE-{rnd.randint(100, 999)}-XX"
        conn.execute("INSERT INTO bookings (plate, spot_id, created_by, status, created_at,"
                     " eta_at, base_rate, role) VALUES (?,?,?,?,?,?,?,?)",
                     (plate, spot, "app", "hold", now - 300, now + 900, 0.95, "student"))
    conn.execute("INSERT INTO settings VALUES ('dynamic', '1')")
    conn.execute("INSERT INTO settings VALUES ('epoch', ?)", (str(time.time()),))      # phones notice that the demo restarted
    import data_gen
    data_gen.seed(conn, now)   # simulated history for Uncertainty and ML
    log(conn, now, "reset")
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def init(conn, now):
    if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
        reset(conn, now)
    conn.executescript(SCHEMA)               # tables that a newer version added; the existing ones stay as they are
    for table, column in (("bookings", "cash_chosen"), ("bookings", "held_before"), ("tariffs", "manual"), ("visits", "real"),
                          ("prices", "low"), ("prices", "high"), ("prices", "demand")):      # keep the demo data
        if column not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} INTEGER DEFAULT 0")
            conn.commit()
