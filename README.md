# MovieLens recommendations with PyTorch

How does a matrix factorization model compare with a neural network for predicting ratings and ranking movies? On a random 80,000 / 10,000 / 10,000 split, **matrix factorization reduced test RMSE by 18.7%** relative to a global-mean predictor.

[Open the notebook](movie_recommendation_svd_vs_ncf.ipynb) · [Get the original MovieLens 100K data](https://grouplens.org/datasets/movielens/100k/)

## Results from the CPU run

| Model | RMSE | MAE | Precision@10 | Recall@10 | Hit rate@10 |
|---|---:|---:|---:|---:|---:|
| Training mean | 1.1202 | 0.9399 | — | — | — |
| Matrix factorization with biases (SVD) | 0.9112 | 0.7162 | 2.92% | 3.63% | 21.19% |
| Neural collaborative filtering (NCF) | 0.9201 | 0.7309 | 2.04% | 2.94% | 17.68% |

The embedding models learn from **100,000 ratings** across 943 users and 1,682 movies, with the validation and test portions reserved for evaluation.

The rating comparison uses the checkpoint with the lowest validation RMSE during training. The shorter four-configuration NCF search is a separate experiment.

For ranking, the notebook excludes movies the user rated in training or validation. A hit means the top ten include at least one movie that the user rated four or five in the test data. Averages include users with at least one such movie.

Unrated candidates have no observed relevance label. A chronological split would answer a different question about future ratings.

## Run

1. Create a Python 3.12 environment and run `python -m pip install -r requirements.txt`.

2. Extract MovieLens 100K so that `data/ml-100k/u.data` and `data/ml-100k/u.item` exist, or set `MOVIELENS_DIR` to the directory containing both files.

3. Run `jupyter notebook movie_recommendation_svd_vs_ncf.ipynb` from the repository root and execute all cells in order.

The notebook uses seed 42. Scores may vary across hardware and library versions.

Set `SAVE_WEIGHTS=1` to save model files locally. The default run reads the original data and leaves it unchanged.

## Data credit

F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, ACM Transactions on Interactive Intelligent Systems 5(4), 2015. [DOI](https://doi.org/10.1145/2827872). GroupLens at the University of Minnesota supplies the dataset separately.
