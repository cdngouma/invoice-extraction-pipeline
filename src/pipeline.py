import argparse
from pathlib import Path
from ocr import run_ocr_batch
from extract import run_extraction_batch

def load_split(split_name: str) -> list[str]:
    split_path = Path(f"../data/splits/{split_name}.txt")
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_name}")
    return split_path.read_text(encoding="utf-8").splitlines()

def main(split_name: str, out_ocr: bool, alias: str = None):
    file_paths = load_split(split_name)

    ocr_output_dir = Path(f"../data/ocr_outputs/{split_name}")
    extraction_output_dir = Path(
        f"../data/extraction_outputs/{split_name}" 
        + (f"/{alias}" if alias else "")
    )

    if out_ocr:
        print(f"Running OCR on {len(file_paths)} files from split: {split_name}")
        run_ocr_batch(file_paths, output_path=ocr_output_dir)

    ocr_output_paths = sorted(ocr_output_dir.glob("*.json"))

    if not ocr_output_paths:
        print(f"Warning: No OCR files found in {ocr_output_dir}. Extraction will be skipped.")
        return

    print(f"Running extraction on {len(ocr_output_paths)} OCR outputs")
    run_extraction_batch(
        ocr_output_paths=ocr_output_paths,
        output_dir=extraction_output_dir
    )

    print("Pipeline completed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Invoice OCR and Extraction Pipeline")
    parser.add_argument(
        "--split", 
        type=str, 
        choices=["dev", "test"], 
        default="dev", 
        help="Which data split to use (dev or test)"
    )
    parser.add_argument(
        "--out_ocr",
        action="store_true",
        help="Run the OCR batch process. If omitted, uses existing OCR files."
    )
    parser.add_argument(
        "--alias",
        type=str,
        help="Optional subfolder name under extraction_outputs/{split}"
    )
    args = parser.parse_args()
    main(split_name=args.split, out_ocr=args.out_ocr, alias=args.alias)