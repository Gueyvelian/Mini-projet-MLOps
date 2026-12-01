import pathlib
from sklearn.datasets import load_breast_cancer

p = pathlib.Path("data/raw")
p.mkdir(parents=True, exist_ok=True)
load_breast_cancer(as_frame=True).frame.to_csv(p / "breast_cancer.csv", index=False)
print("OK")