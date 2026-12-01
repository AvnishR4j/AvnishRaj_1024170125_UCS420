"""
UCS420 Cognitive Computing - Assignment 2 (List, Tuples, Set and Dictionary)
Name: Avnish Raj   Roll No: 1024170125
Run: python assignment_2_collections.py   (user inputs are asked; press Enter to use the default shown)
"""
import random


def ask(prompt, default, cast=float):
    try:
        raw = input(f"{prompt} [default {default}]: ").strip()
    except EOFError:
        raw = ""
    return cast(raw) if raw else default


print("=" * 70, "\nQ1. List operations\n" + "=" * 70)
L = [10, 20, 30, 40, 50, 60, 70, 80]
print("Original L           :", L)
L.extend([200, 300])                       # i. add 200 and 300
print("i.   after adding    :", L)
L.remove(10)                               # ii. remove 10 and 30
L.remove(30)
print("ii.  after removing  :", L)
L.sort()                                   # iii. ascending
print("iii. ascending       :", L)
L.sort(reverse=True)                       # iv. descending
print("iv.  descending      :", L)

print("\n" + "=" * 70, "\nQ2. Tuple operations\n" + "=" * 70)
scores = (45, 89.5, 76, 45.4, 89, 92, 58, 45)
print("scores =", scores)
hi = max(scores)
print(f"i.   highest score = {hi} at index {scores.index(hi)}")
lo = min(scores)
print(f"ii.  lowest score  = {lo}, appears {scores.count(lo)} time(s)")
print("iii. reversed as list:", list(reversed(scores)))
target = ask("iv.  score to search", 76)
if target in scores:
    print(f"     {target} is present, first index = {scores.index(target)}")
else:
    print(f"     {target} is not present in the tuple")

print("\n" + "=" * 70, "\nQ3. 100 random numbers between 100 and 900\n" + "=" * 70)
random.seed(1024170125)
nums = [random.randint(100, 900) for _ in range(100)]


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


odd = [n for n in nums if n % 2]
even = [n for n in nums if n % 2 == 0]
prime = [n for n in nums if is_prime(n)]
print("Numbers:", nums)
print(f"\nOdd numbers   ({len(odd)}): {odd}")
print(f"Even numbers  ({len(even)}): {even}")
print(f"Prime numbers ({len(prime)}): {prime}")

print("\n" + "=" * 70, "\nQ4. Set operations\n" + "=" * 70)
A = {34, 56, 78, 90}
B = {78, 45, 90, 23}
print("A =", A, " B =", B)
print("i.   union (all unique scores)      :", A.union(B))
print("ii.  intersection (common scores)   :", A.intersection(B))
print("iii. symmetric difference (exclusive):", A.symmetric_difference(B))
print("iv.  A subset of B?   ", A.issubset(B), "| B superset of A?", B.issuperset(A))
x = int(ask("v.   score X to remove from A", 56, int))
if x in A:
    A.remove(x)
    print(f"     removed {x}; A is now {A}")
else:
    print(f"     {x} is not present in A")

print("\n" + "=" * 70, "\nQ5. Rename dictionary key 'city' to 'location'\n" + "=" * 70)
# The dictionary was cut off in the question PDF; this is the standard one used with this exercise.
sample = {"name": "Kelly", "age": 25, "salary": 8000, "city": "New York"}
print("Before:", sample)
sample["location"] = sample.pop("city")
print("After :", sample)
