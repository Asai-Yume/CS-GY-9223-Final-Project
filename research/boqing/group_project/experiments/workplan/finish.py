"""Finish the no-network replays and reports as soon as each live-label table is complete."""
import argparse
import concurrent.futures
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from prepare import OUT

SCRIPTS=Path(__file__).resolve().parent
def call(script,*args):
    subprocess.run([sys.executable,str(SCRIPTS/script),*args],check=True)
def process(table,oracles):
    for o in oracles:
        call('replay.py','new/'+table,'--oracle',o)
        if table in ('film','organism','toxic','threat'):call('stress.py',o,table)
def main(external):
    rows=json.loads((OUT/'paid-dry-protocol.json').read_text())['tasks'];pending={r['task']:r['pool'] for r in rows}
    futures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        while pending:
            with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
                ready=dict(db.execute('select task,count(pred) from attempts group by task'))
            for task,n in list(pending.items()):
                if ready.get(task)==n:
                    futures.append(pool.submit(process,task,['human'] if external else ['human','deepseek']));del pending[task]
            for f in futures:
                if f.done():f.result()
            if pending:time.sleep(30)
        for f in futures:f.result()
    if external:
        while len(list((OUT/'replays-v2').glob('*.csv')))<950:time.sleep(10)
    call('analysis.py','paid','votes','bank-human','bank-deepseek')
    call('summarize.py');call('diagnostics.py');call('verify.py');call('report.py');call('package_reports.py')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--deepseek-watcher-already-running',action='store_true')
    main(parser.parse_args().deepseek_watcher_already_running)
