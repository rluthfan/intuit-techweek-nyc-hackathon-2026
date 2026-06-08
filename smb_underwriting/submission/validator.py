"""Thin wrapper around validate_submission.py for programmatic use."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow importing the repo-root validate_submission.py as a module
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from validate_submission import validate_submission, ExpectedSpec  # noqa: E402


def run_validation(submission_dir: str | Path) -> bool:
    """Validate a submission folder and print a report.

    Returns True if PASS, False if FAIL.
    """
    expected_dir = _REPO_ROOT / "expected_ids"
    spec = ExpectedSpec.from_manifest(expected_dir)
    report = validate_submission(submission_dir, spec)

    if report.issues:
        print("\nISSUES")
        print("-" * 70)
        for issue in report.issues:
            tag = "ERROR" if issue.level.value == "error" else "warn "
            print(f"  [{tag}] {issue.deliverable:>5} / {issue.code}: {issue.message}")
        print("-" * 70)

    if report.passed:
        print(f"\nRESULT: PASS  (0 errors, {report.n_warn} warning(s))")
    else:
        print(f"\nRESULT: FAIL  ({report.n_error} error(s), {report.n_warn} warning(s))")

    return report.passed
