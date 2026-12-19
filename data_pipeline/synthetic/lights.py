import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL = "google/owlv2-base-patch16-ensemble"
QUERIES = {  # query text -> kind
    "a street lamp": "street_lamp",
    "a street light head on a pole": "street_lamp",
    "a car headlight": "headlight",
    "a car tail light": "taillight",
    "a traffic light": "traffic_light",
}
THRESH = {"street_lamp": 0.20, "headlight": 0.18, "taillight": 0.18, "traffic_light": 0.25}


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(1e-6, area(a) + area(b) - inter)


def detect(model, processor, image):
    texts = list(QUERIES)
    inputs = processor(text=[texts], images=image, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    # OWLv2 pads to a square; boxes are relative to the padded square of side max(W, H)
    side = max(image.size)
    # transformers >= 4.47 calls this post_process_grounded_object_detection; the 4.38 pinned for training
    # has the same computation (sigmoid score of the best query, boxes scaled to target_sizes) under the old name.
    post = getattr(processor, "post_process_grounded_object_detection", None) or processor.post_process_object_detection
    res = post(out, threshold=min(THRESH.values()), target_sizes=torch.tensor([[side, side]]))[0]
    found = []
    for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
        kind = QUERIES[texts[label]]
        if score < THRESH[kind]:
            continue
        box = [max(0, box[0]), max(0, box[1]), min(image.width, box[2]), min(image.height, box[3])]
        w, h = box[2] - box[0], box[3] - box[1]
        if w < 3 or h < 3 or w * h > 0.15 * image.width * image.height:  # drop specks and whole-car boxes
            continue
        found.append({"kind": kind, "box": [round(v, 1) for v in box], "score": round(score, 3)})
    found.sort(key=lambda d: -d["score"])
    kept = []  # non-maximum suppression across queries
    for d in found:
        if all(iou(d["box"], k["box"]) < 0.4 for k in kept):
            kept.append(d)
    return kept
