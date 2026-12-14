"""Execute the notebook in-place so that every cell carries its real output.

Run:  python src/execute_notebook.py
"""

import os
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "MovieRec_DeepLearning.ipynb")

nb = nbformat.read(NB, as_version=4)
client = NotebookClient(nb, timeout=5400, kernel_name="python3",
                        resources={"metadata": {"path": ROOT}})
t0 = time.time()
client.execute()
nbformat.write(nb, NB)
print(f"executed {len(nb.cells)} cells in {(time.time() - t0) / 60:.1f} min")
