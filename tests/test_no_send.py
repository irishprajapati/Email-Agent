"""AST-based test to enforce that no send functions exist in the codebase.

This test fails if the source code contains any of:
.send(, send_message, sendmail, smtplib, messages().send, drafts().send,
forward, or delete/trash calls.
"""

import ast
import re
import sys
from pathlib import Path
from typing import List


# Patterns that must NOT appear in the source code
FORBIDDEN_PATTERNS = [
    # Gmail API send methods
    r"\.send\(",
    r"\.send_message\(",
    r"\.sendmail\(",
    # smtplib usage
    r"import\s+smtplib|from\s+smtplib",
    # Gmail API drafts/send
    r"messages\(\)\.send",
    r"drafts\(\)\.send",
    # Forward operations
    r"\bforward\b",
    # Delete/trash operations
    r"\bdelete\b",
    r"\btrash\b",
]


def check_no_forbidden_patterns(source_path: Path) -> List[str]:
    """Check a Python source file for forbidden send/delete patterns.

    Returns a list of detected forbidden patterns (empty if clean).
    """
    detected = []
    try:
        with open(source_path, "r", encoding="utf-8") as f:
            source_code = f.read()
    except FileNotFoundError:
        return detected

    # Parse the source as an AST tree
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        # If we can't parse, just do text-based checking
        pass

    # Text-based search for all forbidden patterns
    for pattern in FORBIDDEN_PATTERNS:
        matches = []
        for line_num, line in enumerate(source_code.splitlines(), 1):
            if re.search(pattern, line, re.IGNORECASE):
                matches.append(f"line {line_num}: {line.strip()[:100]}")
        if matches:
            detected.append(f"Pattern '{pattern}': {len(matches)} occurrences")
            detected.extend(matches[:3])  # Show first 3 examples

    return detected


import re


def test_no_send_in_codebase():
    """Main test: fail if any forbidden send/delete patterns found in source."""
    project_root = Path(__file__).parent.parent.parent
    src_dir = project_root / "src" / "email_agent"

    # Check all .py files in the source directory
    failed = False
    all_errors = []

    for py_file in src_dir.rglob("*.py"):
        errors = check_no_forbidden_patterns(py_file)
        if errors:
            failed = True
            all_errors.append(f"=== {py_file} ===")
            all_errors.extend(errors)

    if failed:
        print("\n❌ FORBIDDEN PATTERNS DETECTED IN SOURCE CODE:\n")
        for error in all_errors:
            print(f"  {error}")
        print("\nPlease remove all send/delete/forward calls from the codebase.")
        sys.exit(1)
    else:
        print("\n✅ No forbidden send/delete/forward patterns found in source code.")


if __name__ == "__main__":
    test_no_send_in_codebase()
