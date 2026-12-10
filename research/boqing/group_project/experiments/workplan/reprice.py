"""Complete per-strategy token accounting from the cached answers, without network access."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from datasets import OUT,PAID
from replay import SEEDS
from stress import SETTINGS
from token_costs import metered

SCRIPT=Path(__file__).resolve().parent
LEGACY=['film1/10k','film01/10k','film1/50k','film01/50k','plant/50k','toxicB/natural']
ALL=[*LEGACY,*['new/'+task for task in PAID]]

def run_one(job):
    name,oracle=job
    subprocess.run([sys.executable,str(SCRIPT/'replay.py'),name,'--oracle',oracle],check=True)
    task=name.split('/')[-1]
    if name.startswith('new/') and task in SETTINGS:
        subprocess.run([sys.executable,str(SCRIPT/'stress.py'),oracle,task],check=True)

def ensure(names=None):
    dest=OUT/'replays-v2'
    with (OUT/'offline-token-pricing.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=list(dest.glob('*.csv'))
        if names is None and len(files)==950 and all(map(metered,files)):return
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(run_one,[(name,o) for name in (ALL if names is None else names) for o in ('deepseek','human')]))
        if names is None:
            files=list(dest.glob('*.csv'));assert len(files)==950 and all(map(metered,files))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('names',nargs='*');opts=parser.parse_args();ensure(opts.names or None)
