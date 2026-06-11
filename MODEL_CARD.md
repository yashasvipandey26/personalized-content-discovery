# Model Card

## Intended use

Offline experimentation and prototyping for personalized movie recommendation from explicit ratings.

## Selected model

Truncated SVD is selected for Top-K generation because it achieves the strongest MAP@10 in the included deterministic demo. The bias model is retained as a cold-start and reliability fallback.

## Evaluation

- Per-user temporal holdout: latest two ratings
- Relevant item: actual rating >= 3.5
- Metrics: RMSE and MAP@10
- Candidate set: unseen movies in the evaluated dataset or subset

## Limitations

- Demo metrics are not full Netflix Prize benchmark claims.
- Dense SVD should be replaced with sparse ALS/SVD for full-scale training.
- Explicit ratings do not capture exposure, watch time, skips, or other implicit behavior.
- Diversity, fairness, novelty, and calibration are not directly optimized.

## Responsible operation

Monitor ranking quality by cohort, catalog coverage, popularity concentration, drift, latency, and user feedback. Keep explanations grounded in actual model evidence.
