"""Step 1 - download WMT16 newstest2016 (en-tr) and sample 100 test + 20 dev pairs."""
import sys

from src.data import prepare, load

if hasattr(sys.stdout, "reconfigure"):  # not available inside Jupyter
    sys.stdout.reconfigure(encoding="utf-8")

if __name__ == "__main__":
    prepare()
    print(load("test").head(5).to_string())
