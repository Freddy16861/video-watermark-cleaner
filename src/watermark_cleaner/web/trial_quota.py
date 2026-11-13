"""Persistent daily trial allowance for a loopback origin behind Cloudflare Tunnel."""

from contextlib import closing
from datetime import date
from ipaddress import ip_address
import re
import sqlite3
from uuid import uuid4

from fastapi import HTTPException

COOKIE = "fremover_visitor"
DAILY_LIMIT = 3


def identify(request):
    visitor = request.cookies.get(COOKIE, "")
    fresh = not re.fullmatch(r"[0-9a-f]{32}", visitor)
    peer = request.client.host if request.client else ""
    try:
        address = ip_address(peer)
        if address.is_loopback and "cf-connecting-ip" in request.headers:
            address = ip_address(request.headers["cf-connecting-ip"])
        address = getattr(address, "ipv4_mapped", None) or address
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid client address") from None
    return uuid4().hex if fresh else visitor, str(address), fresh


class TrialQuota:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS trial_use (
                id TEXT PRIMARY KEY, day TEXT NOT NULL, visitor TEXT NOT NULL, ip TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS trial_visitor ON trial_use(day, visitor)")
            db.execute("CREATE INDEX IF NOT EXISTS trial_ip ON trial_use(day, ip)")

    def remaining(self, visitor, ip):
        with closing(sqlite3.connect(self.path)) as db:
            return self._remaining(db, date.today().isoformat(), visitor, ip)

    @staticmethod
    def _remaining(db, day, visitor, ip):
        visitor_count = db.execute("SELECT count(*) FROM trial_use WHERE day=? AND visitor=?", (day, visitor)).fetchone()[0]
        ip_count = db.execute("SELECT count(*) FROM trial_use WHERE day=? AND ip=?", (day, ip)).fetchone()[0]
        return max(0, DAILY_LIMIT - max(visitor_count, ip_count))

    def reserve(self, visitor, ip):
        ticket = uuid4().hex
        day = date.today().isoformat()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self._remaining(db, day, visitor, ip):
                return None
            db.execute("DELETE FROM trial_use WHERE day < ?", (day,))
            db.execute("INSERT INTO trial_use VALUES (?, ?, ?, ?)", (ticket, day, visitor, ip))
        return ticket

    def refund(self, ticket):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM trial_use WHERE id=?", (ticket,))
