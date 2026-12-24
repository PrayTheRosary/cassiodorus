"""Fête (a page-level text recognizer, Zenodo 24602222) as a long-lived process: run by the Kraken environment's Python
(python -I), not imported by Cassiodorus. It imports nothing from Cassiodorus.

Started with a model path, a device (cpu, cuda:0, mps) and a number of threads, it loads the model once, then reads one JSON
job per stdin line:
  {"image": path, "language": ISO 639-3 code or "und", "lines": [{"id": str, "box": [x0, y0, x1, y1]}]}
and writes one JSON line back:
  {"lines": {id: {"text": str, "confidences": [float]}}}
(one confidence per character of text, which has its accents as characters of their own) or {"error": message}.
"""

import json
import os
import sys

LINES = 128  # read at once; their number changes no text, only the time: 32 took a fifth longer
ROWS = 2 ** 27  # scores of an attention held at once: all of a page's 17,000 places against each other take 8 GB


def _sliced(attend, torch):
    """The same attention, some rows of queries at a time."""
    def run(q, k, v, mask=None):
        rows = max(ROWS // (q.shape[0] * q.shape[1] * k.shape[2]), 1)
        if q.shape[2] <= rows:
            return attend(q, k, v, mask)
        return torch.cat([attend(q[:, :, i:i + rows], k, v, mask) for i in range(0, q.shape[2], rows)], 2)
    return run


def _load(model: str, device: str, threads: int):
    import party.fete.network as network
    import torch
    from kraken.models import load_models
    from party.configs import FeteRecognitionInferenceConfig

    torch.set_num_threads(threads)
    network.attend = _sliced(network.attend, torch)
    net = load_models(model)[0]
    where = {"accelerator": device, "device": "auto"} if device in ("cpu", "mps") else {
        "accelerator": "gpu", "device": [int(device.partition(":")[2] or 0)]}
    net.prepare_for_inference(FeteRecognitionInferenceConfig(
        **where, precision="32-true", prompt_mode="boxes", add_lang_token=True, decoder_head="ar",
        bidi_reordering=False, batch_size=LINES))
    return net


def _read(net, languages: set, job: dict) -> dict:
    from kraken.containers import BBoxLine, Segmentation
    from PIL import Image

    language = [job["language"] if job["language"] in languages else "und"]
    lines = [BBoxLine(id=ln["id"], bbox=tuple(ln["box"]), language=language) for ln in job["lines"]]
    if not lines:
        return {"lines": {}}
    seg = Segmentation(type="bbox", imagename=job["image"], text_direction="horizontal-lr", script_detection=False,
                       lines=lines)
    with Image.open(job["image"]) as im:
        return {"lines": {r.id: {"text": r.prediction, "confidences": [round(float(c), 4) for c in r.confidences]}
                          for r in net.predict(im, seg)}}


def main() -> None:
    out, sys.stdout = sys.stdout, sys.stderr  # what the libraries print is no answer
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        net = _load(sys.argv[1], sys.argv[2], int(sys.argv[3]))
        languages = set(net.user_metadata["languages"])
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}), file=out, flush=True)
        return
    print(json.dumps({"ready": True}), file=out, flush=True)
    for raw in sys.stdin:
        try:
            reply = _read(net, languages, json.loads(raw))
        except Exception as e:  # one bad page must not end the worker
            reply = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(reply), file=out, flush=True)


if __name__ == "__main__":
    main()
