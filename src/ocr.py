import json
from pathlib import Path
import paddle
from paddleocr import PaddleOCR

device = "gpu:0" if (
    paddle.device.is_compiled_with_cuda()
    and paddle.device.cuda.device_count() > 0
) else "cpu"

ocr_engine = PaddleOCR(
    lang="en",
    device=device,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False
)

def run_ocr(file_paths: list[str]) -> list[dict]:
    outputs = []
    results = list(ocr_engine.predict(file_paths))
    
    for fp, res in zip(file_paths, results):
        f_name = Path(fp).name
        rec_texts = res.get("rec_texts")
        
        if rec_texts:
            ocr_text = "\n".join(rec_texts)
            outputs.append({
                "file_name": f_name,
                "ocr_text": ocr_text,
                "ocr_status": "success"
            })
        else:
            outputs.append({
                "file_name": f_name,
                "ocr_text": None,
                "ocr_status": "failed"
            })
        
    return outputs

def run_ocr_batch(file_paths: list[str], output_path: str | None = None) -> list[dict]:
    outputs = []
    
    if output_path:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

    batch_size = 8
    
    for batch_idx in range(0, len(file_paths), batch_size):
        batch = file_paths[batch_idx: batch_idx + batch_size]
        batch_outputs = run_ocr(batch)
        outputs.extend(batch_outputs)
        
        if output_path:
            for out in batch_outputs:
                out_file = output_path / f"{Path(out['file_name']).stem}.json"
                with open(out_file, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=4, ensure_ascii=False)
    
    return outputs

if __name__ == "__main__":
    dev_path = Path("../data/splits/dev.txt")
    
    if dev_path.exists():
        img_paths = dev_path.read_text(encoding="utf-8").splitlines()
        run_ocr_batch(img_paths, output_path="../data/ocr_outputs/")
    else:
        print(f"Split file not found: {dev_path}")