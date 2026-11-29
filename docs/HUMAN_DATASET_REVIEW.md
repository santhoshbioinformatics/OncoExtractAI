# Human dataset review

From the project directory:

```sh
make setup
make run-app
```

Open the reviewer at http://127.0.0.1:8501. Keep the configured drafts and PDFs available on local disk. [Local configuration](../configs/README.md)

## Find a report

Enter your reviewer name in the sidebar. Select the **Shared** review lane to continue installed reviews or **Independent** to review under your own name for adjudication. Each independent lane starts with fresh field decisions.

Filter the review queue by cohort, review status, and attention. Search by report ID. The progress bar counts completed reports in the active lane. The app opens the selected machine draft and loads its original PDF for page verification.

Special attention identifies empty or fallback OCR pages and reports whose machine draft failed validation. Existing drafts without current attention metadata show an unknown state. To index those drafts on demand, keep them locally available and run:

```sh
.venv/bin/oncoextract index
```

This command scans the configured drafts and writes only compact attention metadata to the working cache. Reload the workspace to use the updated index.

## Verify pages and annotate fields

1. Compare the original page image with its editable transcription. Correct text, column order, units, and decimal points. Check the verification box after reviewing the entire page.
2. Open the four field cards. Choose a status and enter a value where the status calls for one. Copy the exact quote from the reviewed text and identify its page. Include enough context for the quote to match once.
3. Select `not_documented` only after checking the whole report for the finding. Leave the value blank for absent, negated, or conflicting findings. Record the reason for conflict or uncertainty in notes. Use pT and pN categories explicitly documented by the report.
4. Check the inline validation messages before marking the report complete. Completion requires every page to be verified and every field to meet the existing field and evidence rules. A change to verified page text reopens affected decisions for review.

Text and field edits autosave when committed by their widget. Move focus or press Enter for a single-line field. Use the saved-revision indicator to confirm the write. A stale submission retains its edits and asks you to reload the current revision. Copy any pending changes before reloading. Machine suggestions start hidden. Reviews with AI-assisted attribution display a banner.

Use **Alt+Shift+Left** and **Alt+Shift+Right** to move between pages, **Alt+Shift+F** to open field annotation, and **Alt+Shift+P** to return to page verification. On macOS, use Option in place of Alt. Shortcuts pause while you edit text.

## Adjudicate independent reviews

1. Have two people complete the same report in their respective **Independent** review lanes.
2. Select **Adjudication** in the workspace sidebar. Open **Compare reviews**, then select the report and two reviewers.
3. Compare the field decisions, evidence, and notes. Select the authoritative page text and a source answer for each field. When transcriptions differ, use **Compare verified page text** to inspect the affected pages.
4. Save the final labels. Every selected evidence quote must still match on the selected authoritative page. If it fails, resolve the source transcription or decision in its independent lane and reload the comparison.
5. Open **Export labels**, choose one report or all finalized reports, and prepare the JSON download. The export includes final field values, statuses, evidence coordinates, and exact source-review provenance.

Use two completed human reviews and a human adjudicator to finalize labels. AI-assisted reviews remain available for comparison. Final snapshots record the reviewer choices and the digests of the two source revisions.

Reviewer names are entered in the local session. Confirm the reviewer identities and their independent work when approving snapshots for a study.

## Saved data

Shared edits go to `ONCOEXTRACT_REVIEW_DIR/<report_id>.json`. Its default is `~/.local/share/oncoextract/reviews/`. The original records in `outputs/human_reviews/` are read-only source snapshots. Your first shared save carries forward their revision and history. Independent snapshots live in subdirectories of the same working review directory. Final snapshots live in `ONCOEXTRACT_ADJUDICATION_DIR`.

Keep review JSON and label exports private. Study runs require explicit human approval tied to an exact final snapshot. [Pipeline guide](PIPELINE.md)
