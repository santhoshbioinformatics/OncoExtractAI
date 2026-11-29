# Reviewer guide

Use the pathology dataset reviewer to verify report transcriptions and record four field decisions for TCGA LUAD and LUSC reports. For two-person review, each reviewer works independently before an adjudicator selects the final answers.

## Open the reviewer

Start the app from the project root with Python 3.13 and the configured PDF and draft directories available on local disk.

```sh
make setup
make run-app
```

Open `http://127.0.0.1:8501`. If the study team already runs the app, use the workspace they provide. Enter your assigned name in **Reviewer name**. The app uses that name for attribution and to identify your independent lane. [Local configuration](../configs/README.md) · [Docker setup](QUALITY.md#run-the-reviewer-in-docker)

## Find a report

1. Select **Review** under **Workspace**. Choose the **Shared** lane to continue a team review, including a review from the legacy collection. Choose **Independent** to enter your own decisions for adjudication. An independent lane starts from the machine draft with every page unverified and all field decisions pending.
2. Use **Cohort**, **Status**, and **Special attention** to narrow the queue. Use **Find report** for a full or partial report ID. **Not completed** shows the reports that still need action in the selected lane.
3. Select a report from the **Report** list. The sidebar progress bar counts reviewed reports across the active lane, and the editor progress bar counts verified pages for the selected report.

**Needs attention** identifies a machine extraction failure, a blank draft page, or fallback OCR. **Attention not indexed** means the queue lacks a current flag for that draft. To refresh the flags, run `.venv/bin/oncoextract index` from the project root and reload the app. The index writes to the working cache. [Pipeline guide](PIPELINE.md)

## Verify every page

1. Open **Verify pages**. Use **Page**, **Previous page**, or **Next page** to navigate. Compare the page under **Original PDF** with **Corrected page text**.
2. Correct transcription errors such as misordered columns, missing words, units, or decimal points. Leave the text box to commit the change. Mark **I checked this entire page against the PDF** after checking the whole page.
3. Confirm the **Saved · Revision** badge and the verified-page count before moving on. Editing a verified page clears its verification and resets all four field statuses to `pending`. Reverify the page and revisit the field decisions.

| Shortcut | Action |
| --- | --- |
| `Alt` + `Shift` + `←` or `→` | Go to the previous or next page |
| `Alt` + `Shift` + `F` | Open **Annotate fields** |
| `Alt` + `Shift` + `P` | Return to **Verify pages** |

Use `Option` for `Alt` on macOS. Move focus outside an input before using a shortcut. Shortcuts pause while the editor holds an unsaved change.

## Record the four field decisions

Open **Annotate fields** and use the cards for **Histologic diagnosis**, **Tumor size**, **Pathological T category**, and **Pathological N category**. Record pathological T and N exactly as documented by the report. Use the explicitly reported categories and leave inference from tumor size, node counts, or cohort out of those fields.

For each card, select **Documentation status**, enter a **Verified value** when appropriate, select the **Evidence page**, and paste the **Exact evidence quote**. Open **Verified text for evidence** to copy the quote from the page transcription. The quote must occur exactly once on the selected page. Preserve spacing, case, and punctuation. If the same text appears twice, include more surrounding text. **Show unverified machine suggestions** appears when draft annotations are available.

| Status | What to enter |
| --- | --- |
| `pending` | Use while the decision is unfinished. Resolve it before completion. |
| `supported` | Enter the verified value, evidence page, and exact quote. |
| `not_documented` | Use after checking the entire report for the field. Leave the value blank. An evidence quote is optional. |
| `cannot_be_assigned` | Quote the text stating that the field or category cannot be assigned. Retain an explicitly documented category such as `pNX` in the value field. |
| `negated` | Leave the value blank and quote the explicit negation. |
| `uncertain` | Quote the source text and explain the uncertainty in **Notes or alternatives**. |
| `conflicting` | Leave the value blank. Supply an exact quote and explain the conflicting statements in **Notes or alternatives**. |
| `manual_review_required` | Flag the field for further review. Resolve it before completion. |

When all pages are verified and every card passes validation, select **Mark report complete**. If the button is disabled, check for an absent reviewer name, unsaved changes, or messages below the affected fields. Wait for **Review complete** and the saved-revision badge. A completed review can be downloaded using **Download saved review**. Later field edits return it to **In progress** until you confirm completion again.

## Save edits and resolve conflicts

The app autosaves when you commit a widget change by moving focus, changing a selection, or pressing Enter in a single-line text field. Look for **Saved · Revision** with the updated revision before switching reports or closing the tab.

- **Revision conflict** means the form is behind the saved revision or the draft changed. The editor holds your pending changes while you decide what to keep. Recall or copy those changes into the study’s approved private workspace, then select **Reload saved review**. Compare against the latest revision and reapply the appropriate edits there. Reloading discards the pending form values.
- **Changes could not be saved** means the app kept the edits in the current session. Check the error, resolve the underlying problem, and select **Try saving again**. Use **Reload saved review** to return to the last saved revision.

Use your study's AI-assisted identity, such as `Sandy (AI-assisted)`, for work done with AI assistance. The **AI-assisted review** banner can also reflect prior attribution on a review. The provenance remains in the saved history. Assisted completed reviews can be compared in the adjudication workspace. Final human labels and study ground truth require human-only reviews.

## Adjudicate independent reviews

1. Have two people complete the same report in their own **Independent** lanes under distinct names.
2. Enter your name as adjudicator and open **Workspace** → **Adjudication** → **Compare reviews**. Select the report, **Reviewer A**, and **Reviewer B**.
3. Compare statuses, values, evidence, and notes for all four fields. If page transcriptions differ, open **Compare verified page text**. Choose the **Authoritative page text** and select the answer from reviewer A or B for each field.
4. Select **Save final labels**. Each selected quote must match once on the selected authoritative page. If the choices and text do not align, reconcile the decision or transcription in the relevant independent lane and complete the review again. If the app reports that a source changed, select **Reload both reviews** and recheck your choices.
5. After **Final labels saved** appears, open **Export labels**. Choose a report or **All finalized reports**, select **Prepare JSON**, then **Download final labels**.

The comparison view shows the saved choices once a final adjudication exists. The export contains report IDs, field values and statuses, page and text offsets, and the adjudicator and source revision provenance. Study approval applies to each saved final snapshot and its exact bytes. [Study approval workflow](PIPELINE.md#approve-labels-for-a-model-study)

## Keep review files private

The app saves new shared revisions under `ONCOEXTRACT_REVIEW_DIR`, independent snapshots under its `independent/` subdirectory, and final snapshots under `ONCOEXTRACT_ADJUDICATION_DIR`. Legacy snapshots provide a read-only baseline. The first shared save carries forward the legacy revision and history into the working review. Treat report IDs, text, evidence, PDFs, screenshots, review JSON, and label exports as sensitive. Keep downloads and temporary copies in approved private storage. Use synthetic examples in issues, tests, and pull requests. [Storage configuration](../configs/README.md#source-and-working-paths)

## Troubleshoot the workspace

| What you see | What to check |
| --- | --- |
| No prepared reports | Confirm the configured draft directories are readable and contain prepared drafts. If the study has yet to prepare reports, follow the pipeline guide. |
| No reports match | Reset the cohort, status, attention, and report search filters. Confirm the correct lane and reviewer name. |
| Review unavailable | Ask the study operator to check that the configured working or legacy review is readable and valid. Keep the source record available for recovery. |
| Original PDF could not be opened or source PDF changed | Restore access to the original bytes expected by the draft and review. Ask the operator to reconcile the source paths and versions before continuing. |
| Fewer than two reviewers are available for adjudication | Confirm both reviewers saved complete independent reviews for the same report in the same working directory. |
| Streamlit keyword or dependency error | Start the app with `make setup` and `make run-app` to use the locked project environment. |

[Local configuration](../configs/README.md) · [Pipeline guide](PIPELINE.md)
