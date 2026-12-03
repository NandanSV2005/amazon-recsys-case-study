# Amazon Recommendation Systems – Deep Learning for Product Recommendation

Machine Learning case study (CCA 1), Department of Artificial Intelligence and Machine Learning,
BMS Institute of Technology and Management.

**Team:** S Nishitha (1TD24AI155), SV Nandan (1BY24AI129), Suchit S Ranadev (1TD24AI171), Syed Moinuddin (1BY24AI173)
**Guide:** Prof. Mayuri KP, Assistant Professor

## Problem
Show how deep learning improves product recommendations by learning user–item behaviour.
The code predicts star ratings and recommends the top 10 products for each user.

## Dataset
[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Kaggle / Stanford SNAP),
568,454 reviews. The file `Reviews.csv` is **not** included because of its size. Download it from Kaggle
and place it in this folder.

## Models
1. Popularity and bias baseline
2. Matrix factorisation (MF)
3. Neural collaborative filtering (NCF) – deep learning (GMF + MLP), written from scratch in NumPy

## How to run
```bash
pip install -r requirements.txt
python recsys.py Reviews.csv
```
Takes a few minutes on a normal laptop CPU. The script cleans the data (duplicates, missing values, outliers,
5-core filter), splits it by time (70/10/20), trains the models, and writes:
- `results.json` – all numbers used in the report
- `sample_rows.csv` – sample records
- `fig/` – all figures (EDA and results)

## Results (test set)
| Model | Rating RMSE | NDCG@10 (mean of 5 seeds) | Hit Rate@10 (mean of 5 seeds) |
|---|---|---|---|
| Popularity / Bias | 1.036 | 0.0354 | 0.0985 |
| Matrix factorisation | 1.040 | 0.0326 | 0.1065 |
| Neural CF (deep) | 1.052 | 0.0389 | 0.1203 |

Simple biases are best for rating prediction. For top-10 recommendation, NCF has the best average on all
four ranking measures, but the gain is small and about the same size as the variation between random seeds.
See the report for details and limitations.
