
# Human dataset review

The local review application lists the prepared reports available under the configured draft directories, grouped by LUAD and LUSC. Machine suggestions are hidden by default. Every report requires a reviewer to mark it complete.

## Open the reviewer

From the project directory, after `make setup`:

```sh
.venv/bin/python -m streamlit run review_dataset.py --server.address=127.0.0.1 --server.port=8502 --browser.gatherUsageStats=false
```

Open http://127.0.0.1:8502. `make run-app` starts the same reviewer on port 8501.
Keep the configured drafts and PDFs available on local disk. Cloud placeholders
can delay startup or report loading. [Local configuration](../configs/README.md)

Enter your name, choose a cohort and report, and save before switching pages or reports. If another session saves the report first, the review service rejects the older submission. Copy your pending changes before reloading the latest saved revision.

## Review each report

1. In **Verify page text**, compare the page image with extracted text. Correct transcription, column order, units, and decimal points. Check the verification box and save each page. Blank extraction does not imply a blank source page.
2. In **Annotate fields**, fill diagnosis, tumor size, pT, and pN independently. Copy evidence from the reviewed text, choose its page, and include enough context for the quote to match once. Record conflicting alternatives in notes and quote their context. If evidence crosses pages, or the report remains ambiguous, save it as work in progress for adjudication.
3. Use `not_documented` only after confirming absence across the entire report. Leave the value blank for absence, negation, or conflict. Do not infer staging or use cohort names as reference diagnoses.
4. **Save work in progress** preserves incomplete decisions. **Mark report reviewed** requires every page verified, all fields resolved, and exact evidence for documented findings. Text corrections invalidate prior field decisions and require another annotation review.
5. Use **Needs special attention** for empty or fallback OCR pages and reports whose machine draft failed validation.

## Saved data

New saves go to `ONCOEXTRACT_REVIEW_DIR/<report_id>.json`, which defaults to `~/.local/share/oncoextract/reviews/`. Reviews in `outputs/human_reviews/` are available as read-only source records. Your first save to the working directory uses the source record's revision and history. Files contain corrected page text, values and statuses, exact evidence offsets on completion, reviewer actions, timestamps, and revision numbers. The action history records who took each action and when.

The progress indicator counts completed records in the current dataset, including legacy reviews with AI-assisted attribution. Download a completed report from its review screen. The study pipeline requires a separate human approval tied to the saved revision. Completion verifies workflow requirements and exact text matching. [Pipeline guide](PIPELINE.md)

Use `outputs/dataset_preparation/review_index.md` as a read-only reference and enter decisions in the application.
