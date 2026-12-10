# CFPB Consumer Complaints: Classification and Search

Natural language processing on the public [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/). The project solves two tasks that a bank's complaint team faces:

1. **Classification.** Route each complaint to the right financial product from its free-text narrative.
2. **Search.** Given a short description of a problem, return the most similar past complaints.

> NLP course group assignment. Authors: _add team member names here_.

## Key results

**Classification** (macro-F1, 9 product classes; the test set was scored once, at the end)

| Model | Validation | Test |
|---|---|---|
| Fine-tuned DistilBERT | 0.813 | **0.826** |
| tf-idf + linear SVM | 0.803 | 0.808 |
| Qwen2.5-3B-Instruct, zero-shot with definitions | 0.571 | 0.604 |
| Qwen2.5-3B-Instruct, zero-shot | 0.526 | not scored |
| Qwen2.5-3B-Instruct, few-shot (2 per class) | 0.472 | not scored |

The LLM rows use a sample of 297 complaints, so their scores are noisier than the 3,738 / 3,739 complaints used for the other models.

**Search** (40 queries, judged by an LLM; averages over queries)

| Engine | P@10 | nDCG@10 | MRR |
|---|---|---|---|
| tf-idf | 0.723 | 0.612 | 0.802 |
| **Embedding (all-MiniLM-L6-v2)** | **0.870** | **0.810** | **0.963** |
| Hybrid, alpha 0.5 | 0.823 | 0.755 | 0.933 |
| Hybrid, alpha 0.7 | 0.850 | 0.789 | 0.950 |
| Hybrid, rank fusion | 0.845 | 0.769 | 0.917 |

Takeaways:

- Fine-tuned DistilBERT is about two points of macro-F1 better than the tuned tf-idf baseline, which is much cheaper and easy to explain word by word.
- A small prompted LLM is not competitive with models trained on the labelled complaints, and few-shot prompting was worse than zero-shot.
- The embedding engine beats tf-idf on keyword and natural-language queries (paired bootstrap: nDCG difference 0.198, 95% interval 0.142 to 0.259). Mixing in tf-idf did not help.
- Two human graders agree on 68% of 50 judged pairs (quadratic-weighted kappa 0.615). Judge versus human agreement: _fill in from `results/search/judge_agreement.json`_.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── CFPB_NLP_Unified_Notebook.ipynb      # everything, runs end to end
│   ├── 01_data_and_classic_baseline.ipynb   # data preparation, tf-idf baseline
│   ├── 02_neural_models_and_llm_prompting.ipynb
│   └── 03_search_engines_and_llm_judge.ipynb
├── data/
│   └── README.md                            # where to get data.csv (file is not committed)
├── results/
│   ├── metrics/        # json + confusion matrices per model, grid and CV results
│   ├── figures/        # all figures used in the report
│   └── search/         # per-query scores, significance tests, human labels
└── report/
    └── CFPB_NLP_Report.pdf
```

The unified notebook contains the same code as the three part notebooks. Use the parts to work on one stage, and the unified notebook to reproduce everything.

<!-- PART 1 START -->
<!-- PART 1 END -->

<!-- PART 2 START -->
<!-- PART 2 END -->

<!-- PART 3 START -->
<!-- PART 3 END -->

## How to run

The notebooks are written for **Google Colab** with a GPU runtime (the DistilBERT grid takes about 4 to 7 minutes per configuration on a GPU). Inputs and outputs live on Google Drive.

1. Download the complaints export from the CFPB website (all products, with narratives, from 2023 onwards) and save it as `data.csv`.
2. Create the folder `MyDrive/cfpb_project/` on Google Drive and put `data.csv` in it.
3. Open `notebooks/CFPB_NLP_Unified_Notebook.ipynb` in Colab and choose a GPU runtime.
4. Run all cells. Finished steps are cached (grid results, LLM judgments, embeddings), so an interrupted run continues where it stopped.
5. To score the judge against humans, put the two filled-in labelling sheets in `cfpb_project/results/search/` and run the last cell of the search section.

Settings (seed, number of tuning candidates, model names, `FULL_GRID`, `LLM_N`, `RUN_TEST`) are collected in the setup cell at the top of the notebook.

To run locally instead, install the requirements, remove the Google Drive cell and change `PROJECT_DIR` in the setup cell to a local folder.

## Requirements

`requirements.txt`:

```
numpy
pandas
matplotlib
scikit-learn
joblib
torch
transformers
accelerate
sentence-transformers
openpyxl
```

## Limitations

- The labels are the product fields chosen when the complaint was filed, and some products overlap (for example payment apps and bank accounts, or credit reports and collection accounts). Part of the remaining error is label ambiguity.
- Class capping balances the data, so scores do not describe the real mix of complaints.
- The LLM comparison uses 297 complaints and one small model.
- The 40 search queries were written by the team, and the hybrid weight was compared on the same queries used for reporting.
- The judge is a small model; its reliability is limited by how well it agrees with human graders.

## Data and license

The data are published by the US Consumer Financial Protection Bureau and are not included in this repository. Add your own license for the code here.
