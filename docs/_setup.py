# Loaded by the hidden first cell of every hands-on page. The visible cells then run exactly as they would for a
# reader who starts Python in the repository root with the data linked at data/spires (Setup).
import os, sys, warnings
from pathlib import Path

page = Path(os.environ.get("QUARTO_DOCUMENT_PATH", ".")).resolve() / os.environ.get("QUARTO_DOCUMENT_FILE", "page.qmd")
root = Path.cwd()
while not (root / "recon3d").is_dir():
    if root == root.parent:                                       # without this line the search at / never ends
        raise FileNotFoundError(f"no folder recon3d in {Path.cwd()} or above it: execute pages inside the repository")
    root = root.parent
os.chdir(root); sys.path.insert(0, str(root))
os.environ.setdefault("SPIRES_ROOT", "data/spires")
os.environ.setdefault("GLOG_minloglevel", "1")   # COLMAP's informational log lines (warnings and errors still print)
warnings.simplefilter("error")            # a warning is a finding, as in every lab of the course
# except those the notebook machinery raises about itself (ipykernel warns at shutdown about its own API)
warnings.filterwarnings("default", module="(ipykernel|jupyter_client|IPython|zmq|tornado|traitlets)")

import matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "figure.figsize": (7, 3.6), "axes.grid": True,
                     "grid.color": "#e4e0d8", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.prop_cycle": matplotlib.cycler(color=["#257de0", "#f47230", "#00b894", "#4a4741"]),
                     "font.size": 9})
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=110)

# A figure is shown four times over: for the text column and for a phone, in light and in dark (docs/tools/figures.py).
sys.path.insert(0, str(root / "docs/tools"))
import figures
figures.install(page)
