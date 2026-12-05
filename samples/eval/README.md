# Merck KGaA annual report evaluation set

A harder retrieval test set than the sample handbook: 36 questions over three sections of the
Merck KGaA, Darmstadt, Germany, 2025 Annual Report (54 pages, English, table-heavy).

The PDFs are not committed (they belong to Merck). Download them into this folder:

```bash
curl -L -o samples/eval/merck-ar25-group-info.pdf \
  https://reports.emdgroup.com/en/annualreport/2025/_assets/downloads/inf-group-information-emd-ar25.pdf
curl -L -o samples/eval/merck-ar25-group-figures.pdf \
  https://reports.emdgroup.com/en/annualreport/2025/_assets/downloads/grp-group-emd-ar25.pdf
curl -L -o samples/eval/merck-ar25-financial-statements.pdf \
  https://reports.emdgroup.com/en/annualreport/2025/_assets/downloads/cfs-consolidated-financial-statements-emd-ar25.pdf
```

| File | Pages | Content |
|---|---|---|
| `merck-ar25-group-info.pdf` | 37 | Company profile, strategy, internal management system, R&D |
| `merck-ar25-group-figures.pdf` | 11 | Group key figures, sales by sector/region, balance sheet, financing |
| `merck-ar25-financial-statements.pdf` | 6 | Income statement, balance sheet, cash flow statement, equity |

## Questions (`merck_cases.json`)

| Category | Count | What it tests |
|---|---|---|
| `table` | 11 | Exact figures that live only in financial tables |
| `text` | 7 | Figures stated in running text |
| `paraphrase` | 12 | Questions worded differently from the source (e.g. "best-selling oncology drug" for Erbitux) |
| `cross-language` | 4 | German questions over English text - keyword search cannot match these |
| `unanswerable` | 2 | Not covered by these documents; skipped by the retrieval ablation |

Page numbers in `golden_anchors` are the page of the PDF file (1 = first page), not the page number
printed in the report. Several figures appear in more than one place (net sales is in the income
statement, the key-figures table and the KPI section), so a case can list several acceptable pages;
the ablation counts a hit if any of them is retrieved.

## Run

```bash
python -m app.evaluation.ablation \
  --ingest samples/eval/merck-ar25-group-info.pdf samples/eval/merck-ar25-group-figures.pdf \
           samples/eval/merck-ar25-financial-statements.pdf \
  --cases samples/eval/merck_cases.json \
  --output data/ablation/merck_ablation.json
```
