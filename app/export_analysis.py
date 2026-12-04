"""Human-readable analysis and plot, bundled with Python's standard library."""
import base64
import binascii
from datetime import datetime, timezone
from io import BytesIO
import json
import zlib
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from .spectrum import validate_counts

MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_SESSION_BYTES = 8 * 1024 * 1024
SESSION_FORMAT = "xrfai-analysis-session-v1"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SESSION_HEADER = b"XRFAI analysis\x00\x00"  # PNG zTXt keyword and compression method


def cell(value):
    if isinstance(value, float):
        value = f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value if value is not None else "—").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def rounded_json(value):
    def rounded(item):
        if isinstance(item, float):
            return round(item, 6)
        if isinstance(item, dict):
            return {key: rounded(value) for key, value in item.items()}
        if isinstance(item, list):
            return [rounded(value) for value in item]
        return item
    return json.dumps(rounded(value), ensure_ascii=False)


def utc_date(value):
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return cell(value)


def parameters_text(report):
    calibration = report.get("calibration", {})
    settings = report.get("settings", {})
    model = report.get("model")
    rows = ["XRFAI — MEASUREMENT PARAMETERS", f"Source: {cell(report.get('filename'))}",
            f"Exposure time (s): {cell(report.get('exposure_seconds'))}",
            f"Exported at (UTC): {utc_date(report.get('exported_at'))}",
            f"Excitation source: {cell(report.get('source'))}; environment: {cell(report.get('environment'))}",
            "", "CALIBRATION", f"Mode: {cell(calibration.get('mode'))}",
            f"E (keV) = {cell(calibration.get('offset'))} + {cell(calibration.get('gain'))} × channel",
            "References: " + rounded_json(calibration.get("references", [])),
            "", "PROCESSING", "Display background: " + rounded_json(report.get("background_step3")),
            "Peak processing: " + rounded_json(settings),
            f"Review key: {cell(report.get('review_key'))}",
            "", "MODEL"]
    if model:
        rows += [f"Name: {cell(model.get('name'))}; threshold: {cell(model.get('threshold'))}",
                 f"Checkpoint: {cell(model.get('checkpoint'))}",
                 f"Preprocessing: {cell(model.get('preprocessing'))}",
                 "Element\tScore (not a calibrated probability)\tAbove display threshold"]
        for item in model.get("scores", []):
            rows.append(f"{cell(item.get('element'))}\t{item['score']:.6f}\t{item['score'] >= model['threshold']}")
    else:
        rows.append("Not run. Physical peak review only.")
    rows += ["", "FEATURES AND INTERPRETATIONS",
             "Feature\tType\tEnergy (keV)\tLocal fit\tStatus / retained interpretation\tProposals (not confirmed)"]
    for peak in report["peaks"]:
        proposals = "; ".join(c["label"] for c in peak.get("candidates", []))
        rows.append("\t".join(cell(v) for v in [peak.get("id"), peak.get("origin"),
                    f"{peak['energy_keV']:.6f}", peak.get("display_quality"),
                    peak.get("display_status"), proposals]))
    return "\n".join(rows) + "\n"


def spectrum_text(spectrum):
    """Export the measured counts on the analyzed native channels."""
    rows = ["Channel\tCount\tEnergy (keV)"]
    for channel, count, energy in zip(spectrum.get("channels", []),
                                      spectrum.get("counts", []), spectrum.get("energies", [])):
        rows.append(f"{channel}\t{count}\t{energy:.6f}")
    return "\n".join(rows) + "\n"


def analysis_archive(data):
    report = data.get("report")
    encoded = data.get("image_png")
    if not isinstance(report, dict) or not isinstance(report.get("peaks"), list) or not isinstance(encoded, str):
        raise ValueError("Provide an analyzed spectrum and its PNG plot.")
    if not encoded.startswith("data:image/png;base64,"):
        raise ValueError("The plot must be a PNG image.")
    try:
        image = base64.b64decode(encoded.split(",", 1)[1], validate=True)
    except binascii.Error:
        raise ValueError("Invalid PNG encoding.") from None
    if not image.startswith(PNG_SIGNATURE):
        raise ValueError("Invalid PNG image.")
    if data.get("session") is not None:
        state = validate_session(data["session"])
        # Keep full precision in the PNG metadata without altering its pixels.
        raw = json.dumps({"format": SESSION_FORMAT, "state": state}, ensure_ascii=True,
                         allow_nan=False, separators=(",", ":")).encode("ascii")
        image = embed_session(image, raw)
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("parameters.txt", parameters_text(report).encode("utf-8-sig"))
        archive.writestr("spectrum_analysis.txt", spectrum_text(report.get("spectrum", {})).encode("utf-8-sig"))
        archive.writestr("spectrum.png", image)
    return output.getvalue()


def png_chunks(image):
    """Read PNG chunk boundaries without decoding or recompressing the image."""
    if not image.startswith(PNG_SIGNATURE):
        raise ValueError("Invalid PNG image.")
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(image):
        length = int.from_bytes(image[offset:offset+4], "big")
        end = offset + 12 + length
        if end > len(image):
            break
        kind = image[offset+4:offset+8]
        yield offset, end, kind, image[offset+8:end-4]
        if kind == b"IEND" and length == 0:
            return
        offset = end
    raise ValueError("Incomplete PNG image.")


def embed_session(image, raw):
    if len(raw) > MAX_SESSION_BYTES:
        raise ValueError("The analysis is too large to save for reopening.")
    payload = SESSION_HEADER + zlib.compress(raw)
    chunk = len(payload).to_bytes(4, "big") + b"zTXt" + payload
    chunk += binascii.crc32(chunk[4:]).to_bytes(4, "big")
    parts = [PNG_SIGNATURE]
    for start, end, kind, data in png_chunks(image):
        if kind == b"zTXt" and data.startswith(SESSION_HEADER):
            continue  # Replace any older XRFAI metadata.
        if kind == b"IEND":
            parts.append(chunk)
        parts.append(image[start:end])
    return b"".join(parts)


def session_from_png(image):
    for start, end, kind, data in png_chunks(image):
        if kind != b"zTXt" or not data.startswith(SESSION_HEADER):
            continue
        if binascii.crc32(image[start+4:end-4]) != int.from_bytes(image[end-4:end], "big"):
            raise ValueError("The saved analysis metadata is damaged.")
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(data[len(SESSION_HEADER):], MAX_SESSION_BYTES + 1)
        except zlib.error as error:
            raise ValueError("The saved analysis metadata is damaged.") from error
        if len(raw) > MAX_SESSION_BYTES or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid or oversized saved analysis metadata.")
        return raw
    raise ValueError("This older export or PNG has no reopenable analysis data. Open the original spectrum and export it again.")


def validate_session(state):
    required = {"counts", "calibration", "peakResult", "identificationResult", "backgroundResult",
                "peakDecisions", "manualPeaks", "reviewKey", "view", "filter", "selectedPeak",
                "zoom", "inputs", "labels"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("This file does not contain a complete XRFAI analysis session.")
    validate_counts(state["counts"])
    exposure = state.get("exposureSeconds")
    if exposure is not None and (type(exposure) not in (int, float) or not 0 <= exposure < float("inf")):
        raise ValueError("The saved exposure time is invalid.")
    cal, peaks, identification = state["calibration"], state["peakResult"], state["identificationResult"]
    if (not isinstance(cal, dict) or not isinstance(cal.get("energies"), list)
            or len(cal["energies"]) != len(state["counts"]) or not isinstance(cal.get("references"), list)
            or not isinstance(peaks, dict) or not isinstance(peaks.get("peaks"), list)
            or not isinstance(peaks.get("spectrum"), dict)):
        raise ValueError("The saved calibration or peak analysis is incomplete.")
    if identification is not None and (not isinstance(identification, dict)
            or not isinstance(identification.get("results"), list)
            or identification.get("model") not in ("vit", "cnn_experimental", "cnn_vit", "logistic")):
        raise ValueError("The saved classifier results are invalid.")
    if not all(isinstance(state[key], dict) for key in ("inputs", "labels", "peakDecisions", "zoom")) or not isinstance(state["manualPeaks"], list):
        raise ValueError("The saved display settings or decisions are invalid.")
    if not isinstance(state["labels"].get("filename"), str):
        raise ValueError("Missing measurement name in saved analysis.")
    return state


def read_entry(archive, name, maximum=MAX_SESSION_BYTES):
    info = archive.getinfo(name)
    if info.file_size > maximum:
        raise ValueError("A saved analysis entry is too large.")
    return archive.read(info)


def decode_session(content):
    data = json.loads(content)
    if not isinstance(data, dict) or data.get("format") != SESSION_FORMAT:
        raise ValueError("Choose an XRFAI analysis ZIP or its saved spectrum PNG.")
    return validate_session(data.get("state"))


def archive_session(archive):
    # Continue supporting ZIPs saved before the metadata was moved into the PNG.
    if "analysis.json" in archive.namelist():
        return read_entry(archive, "analysis.json")
    return session_from_png(read_entry(archive, "spectrum.png"))


def read_analysis(content):
    """Open a newly exported individual or campaign archive without extracting files."""
    try:
        if not content.startswith(b"PK"):
            state = decode_session(session_from_png(content) if content.startswith(PNG_SIGNATURE) else content)
            return {"kind": "spectrum", "sessions": [{"path": state["labels"]["filename"], "state": state}]}
        with ZipFile(BytesIO(content)) as archive:
            names = archive.namelist()
            if "analysis.json" in names or "spectrum.png" in names:
                state = decode_session(archive_session(archive))
                return {"kind": "spectrum", "sessions": [{"path": state["labels"]["filename"], "state": state}]}
            if "campaign_summary.json" not in names:
                raise ValueError("This older export has no reopenable analysis data. Open the original spectrum and export it again.")
            summary = json.loads(read_entry(archive, "campaign_summary.json"))
            if not isinstance(summary, dict) or not isinstance(summary.get("samples"), list):
                raise ValueError("Invalid campaign summary.")
            sessions, skipped, total = [], [], 0
            for sample in summary["samples"]:
                if not isinstance(sample, dict):
                    raise ValueError("Invalid campaign measurement.")
                name = sample.get("archive")
                if not name:
                    skipped.append(sample.get("file", "Unknown measurement"))
                    continue
                if not isinstance(name, str) or not isinstance(sample.get("file"), str):
                    raise ValueError("Invalid campaign analysis entry.")
                with ZipFile(BytesIO(read_entry(archive, name))) as inner:
                    raw = archive_session(inner)
                    total += len(raw)
                    if total > MAX_ARCHIVE_BYTES:
                        raise ValueError("The saved campaign is too large to reopen at once.")
                    sessions.append({"path": sample["file"], "state": decode_session(raw)})
            if not sessions:
                raise ValueError("This older campaign export has no reopenable analysis data.")
            return {"kind": "campaign", "sessions": sessions, "skipped": skipped, "model": summary.get("model")}
    except (BadZipFile, KeyError, UnicodeError, RuntimeError, TypeError) as error:
        raise ValueError("Unable to read this XRFAI analysis archive.") from error
