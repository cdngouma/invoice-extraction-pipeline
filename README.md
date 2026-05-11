# Invoice Extraction OCR Pipeline

Local invoice extraction pipeline that converts scanned invoice images into structured fields using OCR, local LLM-based extraction, and schema validation.

## Overview

This project explores how well a local document extraction pipeline can recover key invoice fields from noisy OCR text.

The pipeline combines:
- **PaddleOCR** for text extraction from invoice images
- **Local LLM extraction** for structured field parsing
- **Pydantic schema validation** for output checking
- **Evaluation workflows** for benchmark comparison and failure analysis

The main goal was not just to “make extraction work,” but to identify where the pipeline fails, compare variants, and measure what actually improves performance.

## Extracted Fields

The pipeline extracts the following fields:

- `vendor_name`
- `invoice_number`
- `invoice_date`
- `due_date`
- `currency`
- `subtotal`
- `tax`
- `total`

## Pipeline

1. **OCR**
   - Run PaddleOCR on invoice images
   - Save OCR outputs to JSON

2. **Structured Extraction**
   - Use a local LLM to extract invoice fields from OCR text
   - Output a structured JSON object

3. **Validation**
   - Validate outputs with a schema and business rules
   - Detect malformed or inconsistent extractions

4. **Evaluation**
   - Compare predictions against labeled ground truth
   - Report field-level accuracy, exact-match metrics, and extraction status counts

## Model Variants Evaluated

Three pipeline variants were compared on the dev set:

- **v1** — PaddleOCR + Gemma 3 + base prompt
- **v2** — PaddleOCR + Gemma 3 + improved vendor/total prompt
- **v3** — PaddleOCR + Gemma 4 + improved vendor/total prompt

A retry/correction attempt was also tested, but it did not improve results.

## Dev Results

| Version | Description | n | Validation Rate | Document Exact Match | Vendor | Invoice # | Invoice Date | Due Date | Tax | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | PaddleOCR + Gemma 3 + base prompt | 190 | 1.00 | 0.458 | 0.695 | 0.995 | 0.779 | 0.974 | 0.979 | 0.868 |
| v2 | PaddleOCR + Gemma 3 + vendor/total prompt | 190 | 1.00 | 0.542 | 0.795 | 1.000 | 0.821 | 0.979 | 0.989 | 0.853 |
| v3 | PaddleOCR + Gemma 4 + vendor/total prompt | 190 | 1.00 | 0.821 | 0.863 | 1.000 | 0.989 | 0.989 | 0.989 | 0.942 |

## Test Results

Held-out test performance was lower than dev, especially on:
- `vendor_name`
- `tax`
- `total`

This suggested that the main challenge was not just OCR quality, but **layout loss during OCR linearization**, especially for:
- seller vs. client blocks
- summary/totals sections
- multi-column invoices

## Key Findings

- Prompt refinement improved vendor and date extraction.
- Retry/correction did not help in its current form.
- Model choice had the biggest impact on dev performance.
- Strong dev results did not fully transfer to a harder held-out test set.
- The main remaining bottleneck is **document structure loss**, not just raw text recognition.

## Repo Structure

```text
src/
├── ocr.py
├── extract.py
├── schema.py
├── evaluate.py
└── pipeline.py

notebooks/
├── 01_data_inspection.ipynb
├── 02_pipeline_sanity_check.ipynb
└── 03_pipeline_evaluation.ipynb

data/
├── raw/
├── splits/
├── ground_truth/
├── ocr_outputs/
└── extraction_outputs/
```

## How to Run

1. Run the pipeline

```bash
python src/pipeline.py
```

2. Run evaluation

```bash
python src/evaluate.py --split dev
python src/evaluate.py --split test
```

## Limitations

- OCR currently flattens multi-column layouts into linear text
- Seller/client separation is still fragile on harder invoice templates
- Totals extraction degrades when summary regions are poorly preserved
- The current pipeline is stronger on in-distribution invoices than on more diverse held-out layouts
