# Assignment 6 - NumPy-II using Student Performance data

This submission applies every question in UCS420 Assignment 6 to `student-mat.csv`, the Mathematics portion of the UCI Student Performance dataset. It contains 395 Portuguese secondary-school student records and 33 attributes.

## Run

```bash
python3 assignment6_by_self_dataset.py
```

Only NumPy is required.

## Dataset and mappings

The included source file is `data/student-mat.csv`. It is semicolon-delimited and is loaded only with `numpy.genfromtxt`.

| Assignment part | Dataset-based data used |
| --- | --- |
| Q1 | `absences` for vectorization and Boolean indexing; `G3` converted from a score out of 20 to a percentage |
| Q2 | `G1`, `G2`, and `G3`, arranged as a 395 x 3 grade matrix |
| Q3 | The first 12 values of `G3`, used to demonstrate slices, views, copies, reshape, flatten, and ravel |
| Q4 | `X = [studytime, failures, absences]`; target `y = G3` final grade |

For Q1(a), adding two to `absences` is explicitly a hypothetical adjustment, included to demonstrate the required vectorized addition without changing the raw data. In Q2, `G1`, `G2`, and `G3` are the first, second, and final assessment grades; rows represent students.

## OLS model note

The script implements the assignment's requested equation exactly:

```python
beta = np.linalg.inv(X.T @ X) @ X.T @ y
```

No intercept column is added because the assignment specifies the direct formula. The predicted grade therefore follows that specified no-intercept model; it is a NumPy exercise, not a validated academic prediction system.

## Source

P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, UCI Machine Learning Repository. Dataset page: https://archive.ics.uci.edu/dataset/320/student%2Bperformance
