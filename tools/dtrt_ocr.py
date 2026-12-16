"""Run PaddleOCR 3.x recognition on the predicted text crops."""

import json
import sys
from pathlib import Path

from paddleocr import TextRecognition


def main():
    request, response = (Path(arg) for arg in sys.argv[1:])
    paths = json.loads(request.read_text(encoding="utf-8"))
    name = "PP-OCRv5_server_rec"
    cached = Path(__file__).resolve().parents[1] / ".dtrt-ocr-venv" / "cache" / "official_models" / name
    model = TextRecognition(model_name=name, model_dir=str(cached) if cached.is_dir() else None,
                            device="cpu")
    text = {}
    for output in model.predict_iter(input=paths, batch_size=8):
        result = output.json["res"]
        key = Path(result["input_path"]).stem
        text[key] = result["rec_text"]
    response.write_text(json.dumps(text, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
