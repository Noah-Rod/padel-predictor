# docs/

Reviewers clone this repository and read this folder first, so the required PDFs
must live here under exactly these names.

| File | Due | Content |
| --- | --- | --- |
| `proposal.pdf` | Thu 01.10.2026, 23:59 | Max. 2 pages. Problem statement · originality & motivation · data source & features · system design (with the FTI diagram embedded). Also submitted on ILIAS. |
| `ms2_summary.pdf` | Thu 05.11.2026, 23:59 | Max. 2 pages. What MS2 achieved + a numbered response to every MS1 review point. |
| `ms3_summary.pdf` | Thu 03.12.2026, 23:59 | Max. 2 pages. What MS3 achieved + a numbered response to every MS2 review point. |
| `ms4_summary.pdf` | Sun 10.01.2027, 23:59 | Max. 2 pages. What changed in MS4 + a numbered response to every MS3 review point. |

The repository is graded at the **last commit before each deadline**, so commit
the PDF before 23:59 — not the morning after.

## Working files kept here

| File | Purpose |
| --- | --- |
| `architecture.svg` | The FTI diagram. Embedded in the root `README.md`; embed it in `proposal.pdf` too (the proposal must not use an ASCII diagram). |
| `system.svg` | How the system runs: padelapi.org, the three GitHub Actions pipelines and their triggers, Hopsworks, W&B and Cloud Run, with the secrets and variables each needs. Embedded in the root `README.md`. |
| `proposal.md` | Working draft of the proposal. Edit it, then export to `proposal.pdf`. |
| `ms2_summary.md`, `ms3_summary.md`, `ms4_summary.md` | Working drafts of the milestone summaries; `ms4_summary.md` still waits for the MS3 reviews. |
| `cover.png` | 1280 × 640 social preview for the repository (Settings → General → Social preview) and the mlops-lab.ch showcase. |
| `build_pdf.py` | Markdown to PDF export used for every milestone document. |
| `milestone_summary_template.md` | Structure for each `ms<n>_summary.pdf`, including the response-to-reviewers format. |

## Not in this repository

The course guides (`docs/Guidelines/`) and the reviews and editorial summaries
received for this project (`docs/reviews/`) stay on the author's machine; both
folders are git-ignored. The course material is not for redistribution, and the
reviews were written for the author. Every review point is answered in the next
`ms<n>_summary.pdf`, which is public.

## Exporting a draft to PDF

The checked-in route renders with a headless Chromium and inlines the SVG diagram:

```bash
python docs/build_pdf.py docs/proposal.md      # writes docs/proposal.pdf
```

Any other Markdown-to-PDF route is fine too. With Pandoc:

```bash
pandoc docs/proposal.md -o docs/proposal.pdf \
  --pdf-engine=xelatex -V geometry:margin=2.5cm
```

Check the result is **at most 2 pages** and that the diagram is legible.

## Peer reviews

Reviews written for other projects are uploaded to ILIAS, not committed here. They are anonymous: the file
must carry no name anywhere, **including the PDF metadata** (check File →
Properties before uploading). Naming: `MS<n>_P<projectID>_Reviewer<A|B>.pdf`.
