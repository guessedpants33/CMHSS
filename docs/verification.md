# Local verification

The six reorganised scripts retain the reconstructed analysis methodology. Offline integration tests passed on Python 3.12.16: the collector resumed across mocked pages, deduplicated overlapping results and completed both query tasks; the remaining five stages ran on 60 invented article records using the installed scikit-learn, SciPy, pandas, matplotlib and VADER dependencies. The test checked that expected model, similarity, co-occurrence and sentiment outputs were non-empty.

The real Guardian API was not called; no API key was supplied. The original raw corpus and its settings are not fully available and the report contains an inconsistent category total, so none of the historical findings are claimed as freshly reproduced. Figures are extracted directly from the original report, separate from regenerated results. Do not publish raw licensed news text.
