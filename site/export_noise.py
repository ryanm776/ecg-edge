"""Six seconds of raw and band-passed ECG with heavy baseline drift, for the page's cleaning chapter -> noise.js
  python export_noise.py <Personal_Project>"""
import base64, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from ecg import data, features as F
REC, START, LEN = "121", 594000, 2160
r, _ = data.load_record(REC, os.path.join(sys.argv[1], "data")); x = r.p_signal[:, data.lead_index(r.sig_name, data.LEAD)]; y = F.bandpass_filter(x, r.fs)
b = lambda q: base64.b64encode(np.round(q[START:START + LEN] * 2000).astype("<i2").tobytes()).decode()
open("noise.js", "w").write('window.NOISE={record:"%s",raw:"%s",clean:"%s"};\n' % (REC, b(x), b(y)))
