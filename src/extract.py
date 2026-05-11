import json
from pathlib import Path

from schema import InvoiceFields
from prompts import SYSTEM_PROMPT, build_user_prompt

import instructor


def get_llm_client(model_name="ollama/gemma4:e4b"):
    return instructor.from_provider(model_name)

def extract_invoice_fields(file_name: str, ocr_text: str, client, max_retries: int=2) -> dict:
    try:
        result = client.chat.completions.create(
            response_model=InvoiceFields,
            temperature=0,
            max_retries=max_retries,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(file_name, ocr_text)},
            ],
        )

        return {
            "file_name": file_name,
            "extraction_status": "validated",
            "parsed_fields": result.model_dump(mode="json"),
            "error": None,
        }

    except Exception as e:
        return {
            "file_name": file_name,
            "extraction_status": "failed",
            "parsed_fields": None,
            "error": str(e),
        }

def load_ocr_output(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_extraction_batch(
    ocr_output_paths: list[str] | list[Path],
    output_dir: str | Path | None = None,
    model_name: str = "ollama/gemma4:e4b"
) -> list[dict]:
    client = get_llm_client(model_name)
    results = []

    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    for ocr_path in ocr_output_paths:
        record = load_ocr_output(ocr_path)
        file_name = record["file_name"]
        ocr_text = record.get("ocr_text")

        if not ocr_text:
            result = {
                "file_name": file_name,
                "extraction_status": "skipped",
                "parsed_fields": None,
                "error": "Missing OCR text",
            }
        else:
            result = extract_invoice_fields(file_name, ocr_text, client)

        results.append(result)

        if output_dir:
            out_path = output_dir / f"{Path(file_name).stem}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

    return results

if __name__ == "__main__":
    ocr_dir = Path("../data/ocr_outputs")
    extraction_dir = Path("../data/extraction_outputs")

    ocr_files = sorted(ocr_dir.glob("*.json"))
    run_extraction_batch(ocr_files, output_dir=extraction_dir)