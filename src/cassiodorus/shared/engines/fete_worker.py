"""Fête (a page-level text recognizer, Zenodo 24602222) as a long-lived process: run by the Kraken environment's Python
(python -I), not imported by Cassiodorus. It imports nothing from Cassiodorus.

Started with a model path, a device (cpu, cuda:0, mps) and a number of threads, it loads the model once, then reads one
JSON job per stdin line:
  {"image": path, "language": ISO 639-3 code or "und", "lines": [{"id": str, "box": [x0, y0, x1, y1]}]}
and writes one JSON line back:
  {"lines": {id: {"text": str, "confidences": [float]}}}
(one confidence per character of text, which has its accents as characters of their own) or {"error": message}.
"""

import json
import os
import sys

LINES_PER_BATCH = 128  # read at once; their number changes no text, only the time: 32 took a fifth longer
# scores of an attention held at once: all of a page's 17,000 places against each other take 8 GB
MAX_ATTENTION_SCORES = 2 ** 27


def main() -> None:
    answer_stream, sys.stdout = sys.stdout, sys.stderr  # what the libraries print is no answer
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        model = _load_model(sys.argv[1], sys.argv[2], int(sys.argv[3]))
        languages = set(model.user_metadata["languages"])
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}), file=answer_stream, flush=True)
        return
    print(json.dumps({"ready": True}), file=answer_stream, flush=True)
    for job_line in sys.stdin:
        try:
            reply = _read_lines(model, languages, json.loads(job_line))
        except Exception as e:  # one bad page must not end the worker
            reply = {"error": f"{type(e).__name__}: {e}"}
        print(json.dumps(reply), file=answer_stream, flush=True)


def _load_model(model_path: str, device: str, threads: int):
    import party.fete.network as network
    import torch
    from kraken.models import load_models
    from party.configs import FeteRecognitionInferenceConfig

    torch.set_num_threads(threads)
    network.attend = _slice_attention(network.attend, torch)
    model = load_models(model_path)[0]
    device_options = {"accelerator": device, "device": "auto"} if device in ("cpu", "mps") else {
        "accelerator": "gpu", "device": [int(device.partition(":")[2] or 0)]}
    model.prepare_for_inference(FeteRecognitionInferenceConfig(
        **device_options, precision="32-true", prompt_mode="boxes", add_lang_token=True, decoder_head="ar",
        bidi_reordering=False, batch_size=LINES_PER_BATCH))
    return model


def _slice_attention(attend, torch):
    """The same attention, some rows of queries at a time."""
    def attend_in_slices(q, k, v, mask=None):
        rows_per_slice = max(MAX_ATTENTION_SCORES // (q.shape[0] * q.shape[1] * k.shape[2]), 1)
        if q.shape[2] <= rows_per_slice:
            return attend(q, k, v, mask)
        return torch.cat([attend(q[:, :, i:i + rows_per_slice], k, v, mask)
                          for i in range(0, q.shape[2], rows_per_slice)], 2)
    return attend_in_slices


def _read_lines(model, languages: set, job: dict) -> dict:
    from kraken.containers import BBoxLine, Segmentation
    from PIL import Image

    language = [job["language"] if job["language"] in languages else "und"]
    lines = [BBoxLine(id=ln["id"], bbox=tuple(ln["box"]), language=language) for ln in job["lines"]]
    if not lines:
        return {"lines": {}}
    segmentation = Segmentation(type="bbox", imagename=job["image"], text_direction="horizontal-lr",
                                script_detection=False, lines=lines)
    with Image.open(job["image"]) as image:
        return {"lines": {r.id: {"text": r.prediction, "confidences": [round(float(c), 4) for c in r.confidences]}
                          for r in model.predict(image, segmentation)}}


if __name__ == "__main__":
    main()
