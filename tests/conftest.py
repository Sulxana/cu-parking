"""The tests live on a fixed day, the day of the defense: a promise depends on how busy the weekday is, so a test
that passes on Wednesday must not start to fail at midnight. Any other day:

    CU_DAY=2026-12-21 python -m pytest -q tests
"""
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import clock  # noqa: E402
import db  # noqa: E402

db.DB_PATH = os.path.join(tempfile.mkdtemp(), "test.db")   # for every test file: the real demo database is never touched

DAY = datetime.strptime(os.environ.get("CU_DAY", "2026-12-24"), "%Y-%m-%d")


class FixedDay(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.combine(DAY.date(), datetime.now(tz).time())


clock.datetime = FixedDay
