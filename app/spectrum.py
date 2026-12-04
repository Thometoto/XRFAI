"""Read original one-column spectra without modifying their counts."""
from decimal import Decimal, InvalidOperation
import re

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_SAFE_COUNT = 2**53 - 1  # Exact integers for browser plotting.


def validate_counts(counts):
    if not isinstance(counts, list) or len(counts) < 2:
        raise ValueError("At least two channels of raw counts are required.")
    if any(type(value) is not int or not 0 <= value <= MAX_SAFE_COUNT for value in counts):
        raise ValueError("Counts must be nonnegative whole numbers within the supported numeric range.")
    return counts


def read_spectrum_file(content):
    """Read counts and an optional exposure in the first nonblank line."""
    if isinstance(content, bytes):
        if len(content) > MAX_FILE_BYTES:
            raise ValueError("Please select a file smaller than 8 MB.")
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Expected a UTF-8 text spectrum.") from error
    elif not isinstance(content, str):
        raise ValueError("Expected a text spectrum.")
    if len(content.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("Please select a file smaller than 8 MB.")
    lines = content.lstrip("\ufeff").splitlines()
    header = next((line.strip() for line in lines if line.strip()), "")
    match = re.fullmatch(r"#\s*(\+?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", header)
    exposure_seconds = float(match[1]) if match else None
    if exposure_seconds == float("inf"):
        exposure_seconds = None

    counts = []
    for number, line in enumerate(lines, 1):
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        if not counts and clean.lower() == "counts":
            continue
        if len(re.split(r"[;,\s]+", clean)) != 1:
            raise ValueError(f"Line {number}: expected one column of raw counts.")
        try:
            value = Decimal(clean)
        except InvalidOperation as error:
            raise ValueError(f"Line {number}: invalid count.") from error
        if not value.is_finite() or value < 0 or value > MAX_SAFE_COUNT or value != value.to_integral_value():
            raise ValueError(f"Line {number}: counts must be nonnegative whole numbers within the supported numeric range.")
        counts.append(int(value))
    return {"counts": validate_counts(counts), "exposure_seconds": exposure_seconds}


def read_raw_spectrum(content):
    """Return original counts in zero-based channel order."""
    return read_spectrum_file(content)["counts"]

