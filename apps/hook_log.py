import os
import sys
import atexit
from datetime import datetime

logdir = 'logs'
suffix = datetime.now().strftime("%y%m%d_%H%M")
out = f'{logdir}/record_{suffix}.log'
err = f'{logdir}/error_{suffix[:4]}.log'

os.makedirs(logdir, exist_ok=True)

sys.stdout = open(out, 'w', buffering=1, encoding='utf-8')
sys.stderr = open(err, 'a', buffering=1, encoding='utf-8')
print(f"==== {suffix} ====", file=sys.stderr)

def close_files():
    sys.stdout.flush()
    sys.stdout.close()
    sys.stderr.flush()
    sys.stderr.close()

atexit.register(close_files)