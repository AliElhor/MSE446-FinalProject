import json
import tempfile
import unittest
from datetime import timezone
from pathlib import Path
from unittest.mock import patch

from legacy.audit_ieso import audit, start_time, TORONTO
from legacy.download_ieso import download

HEADER = "Date,Hour,Market Demand,Ontario Demand"


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "PUB_Demand_2024.csv"

    def parse(self, rows, header=HEADER):
        self.path.write_text("\ufeff" + r"\\Created at test time,,," + "\n" + header + "\n" + "\n".join(rows),
                             encoding="utf-8")
        return audit(self.path)

    def test_schema_and_values(self):
        report = self.parse(["15,1,2024-02-29,extra,17"],
                            "Ontario Demand,Hour,Date,New,Market Demand")
        self.assertEqual(report["header_line"], 2)
        self.assertEqual(report["additional_columns"], ["New"])
        self.assertEqual(report["ontario_mw"]["min"], 15)
        self.assertEqual(report["missing_full_year"], 8783)
        self.assertIn("error", self.parse([], "Date,Hour,Market Demand"))
        self.assertIn("error", self.parse([], HEADER+",Hour"))

    def test_duplicates_gaps_and_invalid_cells(self):
        r = self.parse(["2024-01-01,1,12,10", "2024-01-01,1,12,10",
                        "2024-01-01,1,12,11", "2024-01-01,3,inf,",
                        "2024-01-01,2,NULL,-1", "2024-01-01,5,11,10",
                        "2024-02-30,1,0,no", "2024-01-01,0,10,10",
                        "2024-01-01,25,10,10", "short,row", "2023-01-01,1,1,1"])
        self.assertEqual(r["rows"], 11)
        self.assertEqual(r["unique_hours"], 4)
        self.assertEqual(r["missing_inside_span"], 1)
        self.assertEqual(r["null_counts"]["Ontario Demand"], 1)
        self.assertEqual(r["null_counts"]["Market Demand"], 1)
        issues = r["issues"]
        self.assertEqual(issues["exact_duplicate_lines"], [4])
        self.assertEqual(len(issues["duplicate_hours"][0]["records"]), 3)
        for name, expected in [("wrong_width_lines", 1), ("invalid_time", 3),
                               ("invalid_numeric", 2), ("outside_file_year", 1),
                               ("backwards_time_lines", 1), ("nonpositive_mw", 2)]:
            self.assertEqual(len(issues[name]), expected)

    def test_market_hours_through_both_clock_changes(self):
        rows = [f"{day},{h},15,14" for day in ["2024-03-10","2024-11-03"]
                for h in range(1,25) if (day,h) != ("2024-03-10",3)]
        rows.append("2024-11-03,2,15,14")
        dst = self.parse(rows)["toronto_transition_market_days"]
        self.assertEqual(dst["2024-03-10"]["missing_he"], [3])
        self.assertEqual(dst["2024-11-03"]["repeated_he"], [2])
        self.assertEqual(start_time("2024-12-31","24").astimezone(timezone.utc).isoformat(),
                         "2025-01-01T04:00:00+00:00")
        civil = [start_time("2024-11-03",h).astimezone(TORONTO) for h in ("1","2")]
        self.assertEqual([s.hour for s in civil], [1,1])
        self.assertNotEqual(civil[0].utcoffset(), civil[1].utcoffset())

    def test_adjacent_jumps_and_level_outlier(self):
        rows = [f"2024-01-01,{h},14,14" for h in range(1,11)]
        rows.extend(["2024-01-01,11,14,5014", "2024-01-01,13,14,14"])
        r = self.parse(rows)
        self.assertEqual(len(r["issues"]["outside_3iqr"]), 1)
        self.assertEqual([j[-1] for j in r["issues"]["jumps_ge_2500_mw"]], [5000])

    def test_fetch_reuse_and_integrity(self):
        with patch("legacy.download_ieso.urlopen") as get:
            reply = get.return_value.__enter__.return_value
            reply.read.return_value = (HEADER+"\n2024-01-01,1,2,1\n").encode()
            reply.headers = {}
            saved = download(2024, self.path.parent)
            self.assertEqual(saved, download(2024, self.path.parent))
            self.assertEqual(get.call_count, 1)
            self.assertEqual(json.loads((saved.parent/"source.json").read_text())["sha256"],
                             audit(saved)["sha256"])
            saved.write_text("changed")
            with self.assertRaises(ValueError):
                download(2024, self.path.parent)
