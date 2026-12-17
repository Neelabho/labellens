"""On-device OCR with Apple's Vision framework (macOS). Free, fast, no model download."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Line:
    text: str
    confidence: float
    # Normalised bounding box, origin top-left: x, y, w, h in 0..1
    box: tuple[float, float, float, float]


def available() -> bool:
    try:
        import Vision  # noqa: F401

        return True
    except ImportError:
        return False


def recognize(image_bytes: bytes) -> list[Line]:
    """Return text lines in reading order (top to bottom, then left to right)."""
    import Quartz
    import Vision
    from Foundation import NSData

    data = NSData.dataWithBytes_length_(image_bytes, len(image_bytes))
    src = Quartz.CGImageSourceCreateWithData(data, None)
    if src is None:
        raise ValueError("could not decode image")
    cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)  # numbers and units matter more than spelling
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision OCR failed: {err}")
    lines = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        bb = obs.boundingBox()
        x, y, w, h = bb.origin.x, bb.origin.y, bb.size.width, bb.size.height
        lines.append(Line(str(cand[0].string()), float(cand[0].confidence()), (x, 1 - y - h, w, h)))
    return sort_lines(lines)


def sort_lines(lines: list[Line]) -> list[Line]:
    """Group boxes into rows by vertical centre, then order each row left to right."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda x: x.box[1] + x.box[3] / 2):
        cy = ln.box[1] + ln.box[3] / 2
        if rows:
            last = rows[-1][0]
            if abs(cy - (last.box[1] + last.box[3] / 2)) < 0.6 * max(ln.box[3], last.box[3]):
                rows[-1].append(ln)
                continue
        rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda x: x.box[0])]


def rows_text(lines: list[Line]) -> str:
    """Text with one table row per line, cells separated by ' | '."""
    out: list[list[str]] = []
    prev = None
    for ln in lines:
        cy = ln.box[1] + ln.box[3] / 2
        if prev is not None and abs(cy - prev[0]) < 0.6 * max(ln.box[3], prev[1]):
            out[-1].append(ln.text)
        else:
            out.append([ln.text])
        prev = (cy, ln.box[3])
    return "\n".join(" | ".join(r) for r in out)


def recognize_file(path: Path) -> list[Line]:
    return recognize(Path(path).read_bytes())
