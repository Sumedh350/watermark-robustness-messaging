import numpy as np
SEED = 42
METHODS = ["dwtDct", "dwtDctSvd", "rivaGan"]
NBITS = 32
PAYLOAD = np.random.RandomState(SEED).randint(0, 2, NBITS).tolist()  # fixed 32-bit payload
