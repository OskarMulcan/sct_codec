"""Co-authored with Claude Opus 5.5"""

import math
from collections import defaultdict
from datetime import datetime

import pytest

VERIFICATION_CHECKS = {
    "A1": "MDCT: fast DCT-IV and MDCT match their definitions, TDAC reconstructs the input; error < 1e-10 (N = 2 to 4096)",
    "A2": "4N extension has the DCT-IV on odd bins and zero on even bins, error < 1e-9",
    "A3": "Decoder output equals the encoder's reconstruction bit for bit, at the input's length (MDCT, MDCT-top-m, SCT at N = 512, 1024, 2048)",
    "A4": "Entropy coder round trip (dense, sparse, all-zero, large values); bit count equals bits written",
    "A5": "Coefficient-domain error energy equals time-domain error energy on interior frames, rel. 1e-12",
    "A6": "Recorded operation counts equal the closed-form counts per stage, exactly (MDCT, MDCT-top-m; SCT at its defaults, with fresh estimation rounds, and at N = 4096, B = 512, 80 dB)",
    "A7": "SCT bucket filter is flat to 10^(-A/20) in the pass band and below it in the stop band (N = 1024; B = 64, 128, 256 and A = 60, 80, 140 dB wherever the window fits in 4N)",
}

_outcomes: dict[str, list[str]] = defaultdict(list)
_rows: list[dict] = []
_started = datetime.now()


def pytest_addoption(parser):
    parser.addoption("--verification-report", action="store_true", help="write the group A results to results/A/A_<timestamp>.csv")


def pytest_configure(config):
    config.addinivalue_line("markers", "verification(check): test of check A1-A7 in test group A")


def pytest_sessionstart(session):
    global _started
    _started = datetime.now()


def pytest_collection_modifyitems(items):
    for item in items:
        marker = item.get_closest_marker("verification")
        if marker is not None and marker.args[0] not in VERIFICATION_CHECKS:
            raise pytest.UsageError(f"{item.nodeid}: unknown verification check {marker.args[0]}")


@pytest.fixture
def measure(record_property):
    def record(quantity: str, value: float, threshold: float | None = None) -> None:
        record_property("quantity", quantity)
        record_property("value", float(value))
        record_property("threshold", threshold)
    return record


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    marker = item.get_closest_marker("verification")
    if marker is not None and (report.when == "call" or report.failed or report.skipped):
        check = marker.args[0]
        _outcomes[check].append(report.outcome)
        properties = dict(item.user_properties)
        _rows.append({
            "check": check,
            "test": item.nodeid,
            "outcome": report.outcome,
            "quantity": properties.get("quantity"),
            "value": properties.get("value"),
            "threshold": properties.get("threshold"),
        })


def _largest_values(check: str) -> dict[str, float]:
    largest: dict[str, float] = {}
    for row in _rows:
        if row["check"] == check and row["value"] is not None:
            largest[row["quantity"]] = max(largest.get(row["quantity"], -math.inf), row["value"])
    return largest


def pytest_terminal_summary(terminalreporter):
    if not _outcomes:
        return
    terminalreporter.section("verification (test group A)")
    for check, description in VERIFICATION_CHECKS.items():
        results = _outcomes.get(check, [])
        passed = results.count("passed")
        status = "PASS" if results and passed == len(results) else "FAIL" if results else "NOT RUN"
        terminalreporter.write_line(f"{check}  {status:7}  {passed}/{len(results)} tests  {description}")
        for quantity, value in _largest_values(check).items():
            terminalreporter.write_line(f"           largest {quantity} = {value:.3g}")
    if terminalreporter.config.getoption("--verification-report") and _rows:
        # imported here so plain test runs do not depend on the experiments package
        from experiments import descriptor, results_io
        path = results_io.result_path("A")
        results_io.write_rows(path, _rows, descriptor.describe("A", len(_rows), _started, datetime.now()))
        terminalreporter.write_line(f"report: {path}")
