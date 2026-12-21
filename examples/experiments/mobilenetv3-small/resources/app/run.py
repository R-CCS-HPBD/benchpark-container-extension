# SPDX-License-Identifier: Apache-2.0
"""Single-image CPU inference. Exclude preprocessing and session startup."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def measure(model, photo, repeats):
    if not 1 <= repeats <= 100:
        raise ValueError("Use repeats=1..100")
    with Image.open(photo) as image:
        rgb = ImageOps.fit(image.convert("RGB"), (256, 256), method=Image.Resampling.BICUBIC)
        pixels = np.asarray(rgb.crop((16, 16, 240, 240)), dtype=np.float32) / 255
    values = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None], dtype=np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    inputs = {session.get_inputs()[0].name: tensor}
    session.run(None, inputs)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        scores = session.run(None, inputs)[0]
        times.append((perf_counter_ns() - start) / 1e6)
        if scores.shape != (1, 1000) or not np.isfinite(scores).all() or int(scores.argmax()) != 258:
            raise ValueError("Expected ImageNet class 258 (Samoyed) for the pinned image")
    return dict(label="Samoyed", class_index=258, latency_ms=times, median_ms=median(times),
                images_per_second=1000 * repeats / sum(times), onnxruntime=ort.__version__)


if __name__ == "__main__":
    result = measure("/assets/model.onnx", "/assets/dog.jpg", int(sys.argv[1]))
    Path("/results/mobilenet.json").write_text(json.dumps(result, indent=2))
    print("MOBILENET_CLASS", result["label"])
    print("MOBILENET_MEDIAN_MS", result["median_ms"])
    print("MOBILENET_IMAGES_PER_SECOND", result["images_per_second"])
    print("MOBILENET_OK")
