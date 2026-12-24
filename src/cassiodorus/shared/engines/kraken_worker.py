"""Kraken line recognition as a long-lived process: run by the Kraken environment's Python (python -I),
not imported by Cassiodorus. It imports nothing from Cassiodorus.

Started with a model path and device, it loads the model once, then reads one JSON job per stdin line:
  {"image": path, "lines": [{"id": str, "baseline": [[x, y], ...], "boundary": [[x, y], ...]}]}
and writes one JSON line back:
  {"lines": {id: {"text": str, "confidences": [float], "boxes": [[x0, y0, x1, y1]]}}}
(one confidence and box per character of text) or {"error": message}.
"""

import json
import sys

from PIL import Image


def main() -> None:
    from kraken.lib.models import load_any

    model, device = sys.argv[1], sys.argv[2]
    network = load_any(model, device=device)
    print(json.dumps({"ready": True}), flush=True)
    for job_line in sys.stdin:
        try:
            reply = _read_lines(network, json.loads(job_line))
        except Exception as e:  # one bad page must not end the worker
            reply = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(reply), flush=True)


def _read_lines(network, job: dict) -> dict:
    from kraken.containers import BaselineLine, Segmentation
    from kraken.rpred import rpred

    lines = [BaselineLine(id=ln["id"], baseline=[tuple(p) for p in ln["baseline"]],
                          boundary=[tuple(p) for p in ln["boundary"]]) for ln in job["lines"]]
    if not lines:
        return {"lines": {}}
    segmentation = Segmentation(type="baselines", imagename=job["image"], text_direction="horizontal-lr",
                                script_detection=False, lines=lines)
    line_reads = {}
    with Image.open(job["image"]) as image:
        for record in rpred(network, image, segmentation, bidi_reordering=False):
            line_reads[record.id] = {"text": record.prediction, "confidences": [float(c) for c in record.confidences],
                                     "boxes": [_find_cut_box(c) for c in record.cuts]}
    return {"lines": line_reads}


def _find_cut_box(cut) -> list[int]:
    xs, ys = [p[0] for p in cut], [p[1] for p in cut]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


if __name__ == "__main__":
    main()
