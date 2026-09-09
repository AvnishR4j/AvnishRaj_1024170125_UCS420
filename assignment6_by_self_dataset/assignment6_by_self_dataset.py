"""UCS420 Assignment 6 - NumPy-II using the UCI Student Performance dataset.

Dataset: student-mat.csv (395 Portuguese secondary-school Mathematics students).
Run from this directory with: python3 assignment6_by_self_dataset.py
"""

from pathlib import Path

import numpy as np


DATA_FILE = Path(__file__).parent / "data" / "student-mat.csv"
np.set_printoptions(precision=4, suppress=True)


def load_data():
    """Load the semicolon-delimited UCI file as a NumPy structured array."""
    return np.genfromtxt(
        DATA_FILE,
        delimiter=";",
        names=True,
        dtype=None,
        encoding="utf-8",
    )


data = load_data()
absences = data["absences"].astype(int)


def numeric_column(name):
    """Convert numeric fields, including the CSV's quoted G1/G2 values, to float."""
    return np.char.strip(data[name].astype(str), '"').astype(float)


g1 = numeric_column("G1")
g2 = numeric_column("G2")
g3 = numeric_column("G3")

print("UCS420 Assignment 6 - NumPy-II with UCI Student Performance data")
print(f"Dataset: {DATA_FILE.name}; records: {data.size}")

# Q1 - One-dimensional data processing with a real dataset column.
print("\nQ1. Absence and final-grade processing")
adjusted_absences = absences + 2
final_grade_percentage = g3 * 5
high_absence_mask = absences > 10

print("(a) First 10 absences after adding a hypothetical 2-class adjustment:", adjusted_absences[:10])
print("(b) First 10 final grades converted from /20 to percentage:", final_grade_percentage[:10])
print("(c) Absence values greater than 10:", absences[high_absence_mask])
print("(d) Students with more than 10 absences:", np.count_nonzero(high_absence_mask))
print("(e) Vectorization applies arithmetic to the complete NumPy array in compiled code.")
print("    Boolean indexing creates a mask and selects only matching students without a Python loop.")

# Q2 - Three assessment-period grades for every student form a 395 x 3 matrix.
print("\nQ2. Grade matrix: rows = students, columns = G1, G2, G3")
grade_matrix = np.column_stack((g1, g2, g3))
print("Matrix shape:", grade_matrix.shape)
print("(a) Total of all grade entries:", np.sum(grade_matrix))
print("(b) Mean grade entry:", np.mean(grade_matrix))
print("(c) Maximum grade:", np.max(grade_matrix), " Minimum grade:", np.min(grade_matrix))
print("(d) Total for each assessment period [G1, G2, G3]:", np.sum(grade_matrix, axis=0))
print("(e) Total across the three periods for the first 10 students:", np.sum(grade_matrix, axis=1)[:10])
maximum_position = np.unravel_index(np.argmax(grade_matrix), grade_matrix.shape)
assessment_names = np.array(["G1", "G2", "G3"])
print(
    "(f) First maximum position (zero-based):", maximum_position,
    f"-> student {maximum_position[0] + 1}, {assessment_names[maximum_position[1]]}",
)

# Q3 - Views, copies, reshape, indexing, flatten, and ravel using grade data.
print("\nQ3. NumPy views, copies, and shape operations")
original = g3[:6].astype(int).copy()
print("(a) Original (first six final grades):", original)
subset = original[1:5]
print("(b) Subset [1:5]:", subset)
subset[0] = 999
print("(c) After subset[0] = 999; original:", original, " subset:", subset)

copied_array = original[1:5].copy()
copied_array[0] = 500
print("(d) After copied_array[0] = 500; original:", original, " copy:", copied_array)

matrix = g3[:12].astype(int).reshape(3, 4)
print("(e) 3 x 4 matrix from the first 12 final grades:\n", matrix)
print("(f) First row:", matrix[0])
print("    Last row:", matrix[-1])
print("    Second column:", matrix[:, 1])
print("    Rows 1-2, columns 2-3:\n", matrix[1:3, 2:4])

flat_array = matrix.flatten()
ravel_array = matrix.ravel()
print("(g) flatten():", flat_array)
print("    ravel():", ravel_array)
ravel_array[0] = 999
print("(h) After ravel_array[0] = 999, matrix changes:\n", matrix)
flat_array[1] = 500
print("(i) After flat_array[1] = 500, matrix is unchanged at [0, 1]:", matrix[0, 1])
print("(j) Shape:", matrix.shape, " ndim:", matrix.ndim, " size:", matrix.size, " dtype:", matrix.dtype)

# Q4 - OLS: features are study-time category, prior failures, and absences; target is final grade.
print("\nQ4. Ordinary Least Squares prediction of final grade (G3)")
X = np.column_stack((data["studytime"], data["failures"], absences)).astype(float)
y = g3
feature_names = ("studytime", "failures", "absences")

print("(a) Shape of X:", X.shape, " Dimensions of X:", X.ndim)
print("(b) X.T shape:", X.T.shape)
print("    The transpose changes 395 student rows x 3 feature columns into 3 feature rows x 395 student columns.")
xtx = X.T @ X
print("(c) X.T @ X:\n", xtx)
inverse_xtx = np.linalg.inv(xtx)
print("(d) Inverse of X.T @ X:\n", inverse_xtx)
beta = inverse_xtx @ X.T @ y
print("(e) Coefficients [studytime, failures, absences]:", beta)
print("(f) Holding the other features fixed, each coefficient is the predicted change in G3 for a one-unit increase in that feature.")
print(f"    {feature_names[0]}: {beta[0]:.4f} final-grade points per unit")
print(f"    {feature_names[1]}: {beta[1]:.4f} final-grade points per unit")
print(f"    {feature_names[2]}: {beta[2]:.4f} final-grade points per unit")

new_student = np.array([3, 0, 4], dtype=float)
predicted_grade = new_student @ beta
print("(g) New student [studytime=3, failures=0, absences=4]")
print(f"    Predicted final grade: {predicted_grade:.4f} / 20")
