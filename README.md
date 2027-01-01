# CMHSS · Food insecurity and mutual aid in The Guardian

When journalists write about food insecurity, how often do they describe neighbours organising help for one another? I compared that coverage with reporting on food banks, charities and welfare policy.

[**Read the original report (PDF)**](docs/report.pdf) · [Methods and limitations](#10-reconstruction-settings-and-limitations)

The original report states it covers **13,670 articles from 1999 to 2025**. The share matching mutual aid keywords peaked in **2020**. This measures language in the articles collected, not how often people provided mutual aid.

## Original report results

![Mean sentiment by year in the original analysis](results/report/sentiment_trend.png)

![Topic prevalence over time in the original analysis](results/report/topic_trends.png)

These figures were extracted from the original report, not regenerated during validation.

## How the analysis works

| Question | Method |
| --- | --- |
| Which themes changed over time? | LDA topic modelling and yearly topic shares |
| How distinct was the language of mutual aid? | TF-IDF and logistic regression on keyword labels |
| Which articles and terms appeared together or shared language? | Cosine similarity between articles and word co-occurrence within articles |
| How did the tone vary? | VADER sentiment scores by year and category |

**Reproducibility.** The six Python scripts reconstruct the coursework analysis from the report. Some original settings and the source dataset are unavailable. The report’s category counts also differ from its stated total. See [the cross-checks](#13-cross-checks-against-the-final-report) before comparing results.

## Repository layout

- `src/` — data collection, cleaning, modelling, similarity, co-occurrence and sentiment analysis.
- `docs/` — original report and validation notes.
- `results/report/` — figures extracted from the original report (not regenerated).
- `tests/` — mocked API pagination and synthetic pipeline validation.

## 1. Set up the project

Use Python 3.10 or newer. Run these commands in a terminal.

```bash
git clone https://github.com/guessedpants33/CMHSS.git
cd CMHSS
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead of the `source` command.

## 2. Configure the Guardian API key

I obtain an API key from https://open-platform.theguardian.com/access/ and set it as an environment variable. I do not include the key in my submitted source code.

On macOS or Linux:

```bash
export GUARDIAN_API_KEY="YOUR_API_KEY"
```

On Windows PowerShell:

```powershell
$env:GUARDIAN_API_KEY = "YOUR_API_KEY"
```

I run the following commands in the same terminal session from the project root.

## 3. Collect the articles

I collect articles for 1999–2025 and save them as JSON Lines in `data/raw_guardian.jsonl`:

```bash
python -m src.collect_guardian --out data/raw_guardian.jsonl
```

I use two keyword queries covering food insecurity and mutual aid, search by year, and remove duplicate article IDs. I keep the full body text and article metadata returned by the API. I use a 1.1-second delay between requests and a maximum of 450 requests per invocation. If the collector reaches this limit or the API quota, I rerun the same command after the quota permits further requests. I retain the raw file and its checkpoint so collection can resume. I wait for `Collection complete` before building the dataset.

If I already have the original `data/dataset.csv` from the coursework, I can place it in the data directory and begin at step 5, provided it has compatible columns (`id`, `title`, `text`, `year`, `bucket`, and `text_raw` or `date` where needed). I use the original dataset rather than recollecting it when exact corpus reproducibility matters.

## 4. Build the dataset

I convert the JSONL file into a CSV containing article metadata, raw text, cleaned text, year and keyword-derived framing buckets:

```bash
python -m src.build_dataset --raw data/raw_guardian.jsonl --out_csv data/dataset.csv
```

## 5. Run topic modelling and framing classification

I fit an LDA topic model and a TF-IDF logistic regression classifier:

```bash
python -m src.train_models --data data/dataset.csv --out_dir results
```

## 6. Run cosine similarity

I identify the five nearest neighbours of each article using TF-IDF cosine similarity:

```bash
python -m src.cosine_similarity
```

## 7. Run word–word co-occurrence analysis

I calculate document-level co-occurrence counts and extract the 30 most frequent word pairs:

```bash
python -m src.word_cooccurrence
```

## 8. Run sentiment analysis

I use VADER to score the first 4,000 characters of each article and aggregate sentiment by year and framing bucket:

```bash
python -m src.sentiment_analysis --time_grain year --max_chars 4000
```

## 9. Review the results

I find the following outputs in the `results/` directory:

| File | Description |
| --- | --- |
| `topics.txt` | Top words for each LDA topic |
| `topic_prevalence_by_year.csv` | Mean topic proportions by year |
| `topic_trends.png` | Trends for the most variable topics |
| `framing_metrics.txt` | Classification metrics and majority baseline |
| `framing_top_terms.txt` | Terms associated with each framing class |
| `nearest_neighbors.csv` | Five most similar articles per article |
| `top30_word_pairs.csv` | Most frequent document-level word pairs |
| `sentiment_scored.csv` | Article-level sentiment scores |
| `sentiment_by_year.csv` | Yearly sentiment summaries |
| `sentiment_by_bucket.csv` | Sentiment summaries by framing bucket |
| `sentiment_trend_year.png` | Yearly mean compound sentiment plot |

## 10. Reconstruction settings and limitations

I use the following settings in this reconstructed version. The report confirms the main LDA, TF-IDF, co-occurrence and sentiment parameters. Other settings are reconstruction choices:

- Collection: food insecurity, food poverty, food banks, food pantry, free school meals and hunger; mutual aid, community food and community kitchen. The exact query strings are in `src/collect_guardian.py`. I do not impose a UK-only geographic filter, so the corpus can include international stories.
- Preprocessing: lowercase text, remove URLs and non-alphabetic characters, normalise whitespace, and retain a separate raw-text column. I use no NLTK downloads. The exact keyword rules for the four buckets are in `src/build_dataset.py`.
- LDA: count features, 10 topics, English stop words, minimum document frequency 2, maximum document frequency 0.90, batch learning and seed 0, as specified in the report. I use 10 iterations (the scikit-learn default; not specified in the report), extract the top 15 words per topic and plot the five topics with the highest variance in yearly prevalence (the number plotted is a reconstruction choice).
- Framing classification: exclusive `food_insecurity` and `mutual_aid` buckets, stratified 80/20 split, seed 42, TF-IDF unigrams and bigrams, logistic regression, no class weighting. Because labels are keyword-derived, this is a test of lexical separability, not independent validation of journalistic framing.
- Similarity: TF-IDF unigrams and bigrams, minimum document frequency 2, 50,000 features, sublinear term frequency and five neighbours. I calculate similarities in batches to reduce memory use and exclude self-matches.
- Co-occurrence: binary document-term matrix, minimum document frequency 25, maximum document frequency 0.4, up to 6,000 terms, alphabetic token pattern `(?u)\b[a-z]{2,}\b`, English stop words plus selected contraction fragments, reporting and time words. The exact expanded list is reconstructed. Counts represent shared documents, not necessarily adjacent words.
- Sentiment: VADER, 4,000-character cap, positive compound score greater than 0.05, negative score less than -0.05, and neutral otherwise, following the strict inequalities printed in the final report. I reset the row index before joining scores to articles.

I expect recollection and reconstructed settings to produce potentially different article counts, topic numbers, classification metrics and figures from the original report. I do not present reconstructed results as the original results. I also recognise that Guardian coverage does not represent all UK news or the actual prevalence of food insecurity.

## 11. Troubleshooting

If I receive `ModuleNotFoundError`, I reinstall the requirements using the same Python interpreter that runs the scripts. If the API key is not detected, I set the environment variable again in the active terminal. If the API quota is exhausted, I wait for it to reset and resume collection. I keep the raw article text private and follow the Guardian API access terms when sharing data.

## 12. Verification of this reconstruction

The reorganised pipeline has an offline integration test exercising collection pagination, deduplication and resumption with mocked API responses, followed by all five analysis stages on synthetic article text, including VADER. Run:

```bash
python -m unittest discover -s tests -v
```

See [verification notes](docs/verification.md). The original Guardian corpus remains unavailable, so the historical quantitative results are not revalidated by the synthetic fixture. Live Guardian API access requires your own key.

## 13. Cross-checks against the final report

The report gives 13,670 articles, but its four printed bucket counts (12,480, 581, 49 and 119) sum to 13,229. If the total and other three counts are correct, the mutual-aid-only count would be 490. I cannot resolve this discrepancy without the original dataset. I do not hard-code these counts or the report's topic labels, AUCs or sentiment results.

The report does not specify the classifier's exact positive-class definition (including whether the `both` bucket is positive), split, or linear estimator. I retain the reconstructed exclusive-bucket logistic regression as documented above. I use the standalone `vaderSentiment` package rather than NLTK's wrapper. The report describes sentiment/topic correlations and a 2020 mutual-aid peak, but the original values and calculation code are unavailable. Those claims need checking against the original outputs.

