"""Human-readable analysis and plot, bundled with Python's standard library."""
import base64
import binascii
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED


def cell(value):
    return str(value if value is not None else "—").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def analysis_text(report):
    calibration = report.get("calibration", {})
    settings = report.get("settings", {})
    model = report.get("model")
    rows = ["XRFAI — ANALYSIS", f"Source: {cell(report.get('filename'))}",
            f"Exported at (UTC): {cell(report.get('exported_at'))}",
            f"Excitation source: {cell(report.get('source'))}; environment: {cell(report.get('environment'))}",
            "", "CALIBRATION", f"Mode: {cell(calibration.get('mode'))}",
            f"E (keV) = {cell(calibration.get('offset'))} + {cell(calibration.get('gain'))} × channel",
            "References: " + json.dumps(calibration.get("references", []), ensure_ascii=False),
            "", "PROCESSING", "Display background: " + json.dumps(report.get("background_step3"), ensure_ascii=False),
            "Peak processing: " + json.dumps(settings, ensure_ascii=False),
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
                    f"{peak['energy_keV']:.5f}", peak.get("display_quality"),
                    peak.get("display_status"), proposals]))
    rows += ["", "NOTES", cell(report.get("notice")),
             "Unresolved proposals are not detections. User decisions are distinguished from automatic interpretations.",
             "Local fit quality is descriptive; it is not an element-presence probability.",
             "The PNG preserves the current graph view (including zoom and displayed markers).",
             "Plot view: " + json.dumps(report.get("plot_view"), ensure_ascii=False),
             "", "ANALYSIS SPECTRUM — ORIGINAL AND SNIP-CORRECTED NATIVE BINS",
             "Channel\tEnergy (keV)\tMeasured counts\tEstimated background\tCorrected counts"]
    spectrum = report.get("spectrum", {})
    for ch, e, n, b, corrected in zip(spectrum.get("channels", []), spectrum.get("energies", []),
                                     spectrum.get("counts", []), spectrum.get("background", []),
                                     spectrum.get("corrected", [])):
        rows.append(f"{ch}\t{e:.7f}\t{n}\t{b:.6f}\t{corrected:.6f}")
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
    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG image.")
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("analysis.txt", analysis_text(report).encode("utf-8-sig"))
        archive.writestr("spectrum.png", image)
    return output.getvalue()
