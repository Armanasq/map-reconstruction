"""Share of equal bytes of a real sweep against the shift: the period of the records without a header (Chapter 11, programming exercise).

    python -m labs.ch11.record_size OUT.json

Known answer: the header of the file states 48 bytes per record.
"""
import json, sys
from pathlib import Path
import numpy as np
from recon3d import spires as SP
from recon3d.pcd import pcd_header

sw = SP.Sweeps("kb04"); b = sw.z.read(sw.names[3000]); off, dtype, _ = pcd_header(b)
d = np.frombuffer(b[off:len(b) - 200_007], np.uint8)
same = {s: float(np.mean(d[s:] == d[:-s])) for s in range(1, 201)}
out = dict(header_record_bytes=dtype.itemsize, K1=dict(PASS=max(same, key=same.get) == dtype.itemsize), share={s: round(same[s], 3) for s in (24, 29, 48, 72, 96)},
           median_shift=round(float(np.median([same[s] for s in range(1, 101)])), 3))
print(out); Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
