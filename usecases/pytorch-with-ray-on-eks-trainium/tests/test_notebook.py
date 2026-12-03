"""Execute the whole notebook top to bottom on the laptop stack (~5 min).

    .venv/bin/python -m pytest -q tests/test_notebook.py -m notebook
"""

from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.notebook
def test_notebook_executes(stack):
    from nbclient import NotebookClient
    nb = nbformat.read(ROOT / "emulator-who-really-runs-your-training-job.ipynb", 4)
    NotebookClient(nb, timeout=1200, kernel_name="comic-ray",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors
