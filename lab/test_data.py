"""python -m unittest lab.test_data     (LiveCheck needs the network; LAB_OFFLINE=1 skips it)"""
import email.message
import email.utils
import io
import json
import multiprocessing
import os
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

from lab import data
from market import Candle

H4, DAY = 4 * 3600, 86400
Y2021, Y2022 = data._year_start(2021), data._year_start(2022)


def bar(t, o=10.0, h=12.0, l=9.0, c=11.0, v=5.0):
    return [int(t * 1000), str(o), str(h), str(l), str(c), str(v), 0, "0", 1, "0", "0", "0"]


class Response(io.BytesIO):
    def __init__(self, body, now):
        super().__init__(body)
        self.headers = {"Date": email.utils.formatdate(now, usegmt=True)}


class Exchange:
    """Answers like Binance: rows from startTime to endTime, at most `cap` of them."""

    def __init__(self, now, step=H4, since=0, cap=1000, lag=0):
        self.now, self.step, self.since, self.cap = now, step, since, cap
        self.missing, self.replace, self.failures, self.calls = set(), {}, [], []
        self.lag = lag        # bars at the live end not published yet

    def __call__(self, request, timeout):
        url = urllib.parse.urlsplit(request.full_url)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        self.calls.append(q)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, bytes):
                return Response(failure, self.now)
            if failure is not None:
                raise failure
        first, last = int(q["startTime"]), int(q["endTime"])
        cap = min(self.cap, int(q["limit"]))
        rows = []
        if "fundingRate" in url.path:
            t = -(-first // 28800000) * 28800000
            while len(rows) < cap and t + 3 <= min(last, self.now * 1000):
                if t + 3 >= first:
                    rows.append({"symbol": q["symbol"], "fundingTime": t + 3, "fundingRate": "0.0001"})
                t += 28800000
        else:
            t = -(-max(first, self.since * 1000) // (self.step * 1000)) * self.step
            while len(rows) < cap and t * 1000 <= last and t <= self.now - self.lag * self.step:
                if t not in self.missing:
                    rows += self.replace.get(t, [bar(t)])
                t += self.step
        return Response(json.dumps(rows).encode(), self.now)


def http_error(code, retry_after=None):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError("http://x", code, "x", headers, io.BytesIO())


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name) / "lab"
        self.sleeps = []
        self.patch(data, "CACHE_DIR", self.dir)
        self.patch(data.time, "sleep", self.sleeps.append)

    def patch(self, target, name, value):
        p = mock.patch.object(target, name, value)
        p.start()
        self.addCleanup(p.stop)

    def exchange(self, now, **kw):
        fake = Exchange(now, **kw)
        self.patch(data.urllib.request, "urlopen", fake)
        self.patch(data, "_now", lambda: fake.now)
        return fake


class Loading(Case):
    def test_pages_a_year_without_gaps_or_repeats(self):
        fake = self.exchange(Y2022 + 30 * DAY)
        bars = data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")
        self.assertEqual([b.t for b in bars], list(range(Y2021, Y2022, H4)))
        self.assertEqual(bars[0], Candle(Y2021, 10, 12, 9, 11, 5))
        self.assertEqual(len(fake.calls), 3)

    def test_short_pages_are_not_taken_as_the_end(self):
        self.exchange(Y2022 + 30 * DAY, cap=7)
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")), 365 * 6)

    def test_start_is_included_and_end_is_not(self):
        self.exchange(Y2022)
        bars = data.load("BTCUSDT", "4h", Y2021 + 1, Y2021 + 3 * H4)
        self.assertEqual([b.t for b in bars], [Y2021 + H4, Y2021 + 2 * H4])

    def test_open_bar_is_dropped_then_added_once_closed(self):
        fake = self.exchange(Y2021 + 10 * H4 + 60)
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2026-01-01")), 10)
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2026-01-01")), 10)
        self.assertEqual(len(fake.calls), 2)        # one page, one empty page, then the cache
        fake.now += H4
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2026-01-01")), 11)

    def test_exchange_clock_wins_over_a_fast_pc_clock(self):
        fake = self.exchange(Y2021 + 10 * H4 + 60)
        self.patch(data, "_now", lambda: fake.now + H4)
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")), 10)

    def test_a_late_bar_is_asked_for_again(self):
        fake = self.exchange(Y2021 + 10 * H4 + 60, lag=2)
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")), 9)
        fake.lag = 0
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")), 10)

    def test_longer_range_extends_and_keeps_the_old_year(self):
        fake = self.exchange(Y2022 + 40 * DAY, step=DAY)
        data.load("BTCUSDT", "1d", "2021-03-01", "2021-04-01")
        before = (self.dir / "BTCUSDT_1d_2021.json").read_bytes()
        calls = len(fake.calls)
        bars = data.load("BTCUSDT", "1d", "2021-01-01", "2022-02-01")
        self.assertEqual([b.t for b in bars], list(range(Y2021, Y2022 + 31 * DAY, DAY)))
        self.assertEqual((self.dir / "BTCUSDT_1d_2021.json").read_bytes(), before)
        self.assertTrue(all(int(c["startTime"]) >= Y2022 * 1000 for c in fake.calls[calls:]))

    def test_nothing_before_the_listing(self):
        since = Y2021 + 100 * DAY
        self.exchange(Y2022 + DAY * 2, step=DAY, since=since)
        self.assertEqual(data.load("SOLUSDT", "1d", "2021-01-01", "2022-01-01")[0].t, since)

    def test_development_range_never_touches_a_later_year(self):
        self.exchange(data._year_start(2026), step=DAY)
        data.load("BTCUSDT", "1d", "2024-01-01", "2025-01-01")
        self.assertEqual([p.name for p in self.dir.iterdir()], ["BTCUSDT_1d_2024.json"])

    def test_bad_arguments(self):
        for args in (("BTCUSDT", "1h", "2021-01-01", "2022-01-01"),
                     ("../x", "4h", "2021-01-01", "2022-01-01"),
                     ("BTCUSDT", "4h", "2022-01-01", "2021-01-01"),
                     ("BTCUSDT", "4h", "2021-1-x", "2022-01-01"),
                     ("BTCUSDT", "4h", Y2021 * 1000, Y2022 * 1000),
                     ("BTCUSDT", "4h", True, Y2022)):
            with self.subTest(args), self.assertRaises(ValueError):
                data.load(*args)


class Funding(Case):
    def test_exact_times_and_live_end(self):
        fake = self.exchange(Y2021 + 3 * 28800 + 3600)
        rates = data.funding("BTCUSDT", "2021-01-01", "2022-01-01")
        self.assertEqual(rates, [(Y2021 + i * 28800 + 0.003, 0.0001) for i in range(4)])
        fake.now += 28800
        self.assertEqual(len(data.funding("BTCUSDT", "2021-01-01", "2022-01-01")), 5)

    def test_full_year_across_pages(self):
        self.exchange(Y2022 + 5 * DAY)
        rates = data.funding("BTCUSDT", "2021-01-01", "2022-01-01")
        self.assertEqual(len(rates), 1095)
        self.assertEqual(len({t for t, _ in rates}), 1095)


class Quality(Case):
    def check(self, **kw):
        fake = self.exchange(Y2022 + 5 * DAY)
        for name, value in kw.items():
            setattr(fake, name, value)
        return data.quality("BTCUSDT", "4h", "2021-01-01", "2022-01-01")

    def test_clean(self):
        q = self.check()
        self.assertTrue(q["ok"])
        self.assertEqual((q["bars"], q["expected"], q["gaps"]), (2190, 2190, []))

    def test_gaps_are_grouped_and_not_filled(self):
        a, b = Y2021 + 5 * H4, Y2021 + 50 * H4
        q = self.check(missing={a, a + H4, b})
        self.assertEqual((q["missing"], q["gaps"], q["ok"]), (3, [(a, 2), (b, 1)], False))
        self.assertEqual(len(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")), 2187)

    def test_bad_duplicate_empty_and_misaligned_bars(self):
        t = [Y2021 + i * H4 for i in range(20)]
        q = self.check(replace={
            t[3]: [bar(t[3], h=1.0)], t[5]: [bar(t[5]), bar(t[5])],
            t[7]: [bar(t[7], v=0)], t[9]: [bar(t[9]), bar(t[9] + 60)]})
        self.assertEqual([q[k] for k in ("bad_bars", "missing", "duplicates", "zero_volume", "misaligned")],
                         [1, 1, 1, 1, 1])
        times = [b.t for b in data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")]
        self.assertNotIn(t[3], times)
        self.assertEqual(times, sorted(set(times)))

    def test_unclosed_bars_are_not_called_missing(self):
        self.exchange(Y2021 + 10 * H4 + 60)
        q = data.quality("BTCUSDT", "4h", "2021-01-01", "2026-01-01")
        self.assertEqual((q["expected"], q["missing"]), (10, 0))


class Failures(Case):
    def run_with(self, *failures):
        fake = self.exchange(Y2022 + 5 * DAY)
        fake.failures = list(failures)
        return data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01")

    def assertNothingSaved(self):
        self.assertEqual(list(self.dir.glob("*")) if self.dir.exists() else [], [])

    def test_waits_as_long_as_told(self):
        self.assertEqual(len(self.run_with(http_error(429, 7), http_error(418, 30))), 2190)
        self.assertEqual(self.sleeps, [7, 30])

    def test_long_ban_is_reported_at_once(self):
        with self.assertRaisesRegex(data.DataError, "418.*9000"):
            self.run_with(http_error(418, 9000))
        self.assertEqual(self.sleeps, [])

    def test_passing_failures_are_retried(self):
        self.assertEqual(len(self.run_with(http_error(502), TimeoutError(), b"<html>")), 2190)

    def test_failure_part_way_saves_nothing(self):
        with self.assertRaisesRegex(data.DataError, "cannot reach"):
            self.run_with(None, *[urllib.error.URLError("down")] * data.TRIES)
        self.assertNothingSaved()

    def test_refusal_is_not_retried(self):
        with self.assertRaisesRegex(data.DataError, "451.*refused"):
            self.run_with(http_error(451))
        self.assertEqual(self.sleeps, [])

    def test_unusable_pages(self):
        ok = bar(Y2021)
        for page in ({"code": 1}, [bar(Y2021 + H4), ok], [bar(Y2021 - H4)], [ok[:3]],
                     [ok[:1] + ["nan"] + ok[2:]], [None]):
            with self.subTest(page), self.assertRaises(data.DataError):
                self.run_with(json.dumps(page).encode())
            self.assertNothingSaved()

    def test_damaged_cache_is_downloaded_again(self):
        good = self.run_with()
        path = self.dir / "BTCUSDT_4h_2021.json"
        saved = json.loads(path.read_bytes())
        short = dict(saved, rows=saved["rows"][:-1])
        for text in ("", path.read_text()[:5000], "[]", json.dumps(short),
                     json.dumps(dict(saved, symbol="ETHUSDT"))):
            path.write_text(text)
            self.assertEqual(data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01"), good)

    def test_leftover_temp_file_is_ignored(self):
        self.dir.mkdir()
        (self.dir / "BTCUSDT_4h_2021.json.1.x.tmp").write_text("{")
        self.assertEqual(len(self.run_with()), 2190)

    def test_unwritable_cache_still_returns_the_data(self):
        self.patch(data.os, "replace", mock.Mock(side_effect=PermissionError("busy")))
        with self.assertWarns(UserWarning):
            self.assertEqual(len(self.run_with()), 2190)
        self.assertNothingSaved()


def _hammer(folder, results):
    """In a child process: rewrite and read one file over and over."""
    data.CACHE_DIR = Path(folder)
    path = data.CACHE_DIR / "BTCUSDT_4h_2021.json"
    rows = [[(Y2021 + i * H4) * 1000, 10.0, 12.0, 9.0, 11.0, 5.0] for i in range(2190)]
    saved = {"format": 1, "symbol": "BTCUSDT", "kind": "4h", "year": 2021,
             "complete_to": Y2022, "count": len(rows), "rows": rows}
    broken = 0
    for _ in range(25):
        data._write(path, saved)
        broken += data._read(path, "BTCUSDT", "4h", 2021) != saved
    results.put(broken)


class Sharing(unittest.TestCase):
    def test_parallel_processes_never_see_a_partial_file(self):
        with tempfile.TemporaryDirectory() as folder:
            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            workers = [context.Process(target=_hammer, args=(folder, results)) for _ in range(4)]
            for w in workers:
                w.start()
            self.assertEqual([results.get(timeout=60) for _ in workers], [0] * 4)
            for w in workers:
                w.join()
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["BTCUSDT_4h_2021.json"])


@unittest.skipIf(os.environ.get("LAB_OFFLINE"), "offline")
class LiveCheck(unittest.TestCase):
    def test_real_bars_and_funding(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(data, "CACHE_DIR", Path(folder)):
            q = data.quality("BTCUSDT", "1d", "2021-01-01", "2022-01-01")
            self.assertEqual((q["bars"], q["ok"]), (365, True))
            days = {b.t: b for b in data.load("BTCUSDT", "1d", "2021-01-01", "2022-01-01")}
            parts = {}
            for b in data.load("BTCUSDT", "4h", "2021-01-01", "2022-01-01"):
                parts.setdefault(b.t // DAY * DAY, []).append(b)
            for t, day in days.items():         # six 4h bars must rebuild each daily bar
                p = parts[t]
                self.assertEqual((p[0].o, max(b.h for b in p), min(b.l for b in p), p[-1].c),
                                 (day.o, day.h, day.l, day.c))
            self.assertEqual(len(data.funding("BTCUSDT", "2021-01-01", "2022-01-01")), 1095)


if __name__ == "__main__":
    unittest.main()
