
# Human dataset review

The local review application contains all 250 prepared reports, grouped by LUAD and LUSC. Machine suggestions are hidden by default. No report is marked reviewed automatically.

## Open the reviewer

From the project directory:

```sh
.venv/bin/python -m streamlit run review_dataset.py --server.address=127.0.0.1 --server.port=8502 --browser.gatherUsageStats=false
```

Open http://127.0.0.1:8502. The repaired `.venv` links to a local environment
outside cloud-synced Documents; no plugin-discovery workaround is required.
Prepared drafts under `outputs/dataset_preparation` and the original PDFs must
also be downloaded locally before review. Cloud placeholders in those data
folders can delay startup or report loading even when Python packages are healthy.

Use one reviewer/session at a time. Enter your name, choose a cohort and report, and save before switching pages or reports. Unsaved form edits are not persisted.

## Review each report

1. In **Verify page text**, compare the page image with extracted text. Correct transcription, column order, units, and decimal points. Check the verification box and save each page. Blank extraction does not imply a blank source page.
2. In **Annotate fields**, fill diagnosis, tumor size, pT, and pN independently. Copy evidence from the reviewed text, choose its page, and include enough context for the quote to match once. Record conflicting alternatives in notes and quote their context. If evidence crosses pages, or the report remains ambiguous, save it as work in progress for adjudication.
3. Use `not_documented` only after confirming absence across the entire report. Leave the value blank for absence, negation, or conflict. Do not infer staging or use cohort names as reference diagnoses.
4. **Save work in progress** preserves incomplete decisions. **Mark report reviewed** requires every page verified, all fields resolved, and exact evidence for documented findings. Text corrections invalidate prior field decisions and require another annotation review.
5. Use **Needs special attention** for empty/fallback OCR pages and reports whose rule extraction failed. This queue does not replace review of the other reports.

## Saved data

Reviews are stored in `outputs/human_reviews/<report_id>.json`, separately from the original PDFs and preparation drafts. Files contain corrected page text, human values/statuses, exact evidence offsets on completion, reviewer actions, timestamps, and revision numbers. The action history is a log, not a full historical snapshot of earlier text.

The progress indicator counts completed human reviews. Download a completed report from its review screen. Training eligibility stays false until independent adjudication and a separate validated training export. Completion verifies workflow requirements and exact text matching; it does not establish clinical correctness.

The existing `outputs/dataset_preparation/review_index.md` remains a read-only reference. Enter decisions in this application rather than maintaining a second set in the Markdown files.
