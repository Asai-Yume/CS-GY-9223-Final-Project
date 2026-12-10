"""Prepare or run the paired, live Toxic Conversations prompt experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import getpass
import json
import os
import random
import threading
import time

import requests

import deepseek_smoke as api
import toxic_experiment as toxic

OUT = toxic.ROOT / 'artifacts/toxic-prompt-ab-v1'
POOL = 'natural/all-train'
N = 1200
SEED = 2026120904
BOOTSTRAP_SEED = 2026120914
MAX_ATTEMPTS = 2
ADDENDUM = (
    'Predict the crowd label for this comment. Each independent reader rates it as very toxic, '
    'toxic, slightly toxic or hard to say, or not toxic. Only the first two ratings count as a '
    'positive vote. Answer yes if you expect at least half of readers to cast a positive vote, '
    'and no otherwise. '
)
PROMPTS = {'A': toxic.SYSTEM, 'B': toxic.SYSTEM.replace('The supplied comment', ADDENDUM + 'The supplied comment')}
ARMS = ('A', 'B')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    api.save(temporary, data)
    temporary.replace(path)


def prepare():
    with (toxic.ROOT / 'artifacts/toxic-deep-dive-v1/illustrative-errors.csv').open() as stream:
        seen = {r['row_id'] for r in csv.DictReader(stream)}
    prior_examples = json.loads((toxic.OUT / 'natural-10k-error-examples.json').read_text())
    seen.update(r['row_id'] for group in prior_examples.values() for r in group)
    population = toxic.rows_for(POOL)
    eligible = sorted((r for r in population if r['row_id'] not in seen), key=lambda r: r['row_id'])
    assert len(eligible) + len(seen) == len(population) == 49880
    rng = random.Random(SEED)
    rows = rng.sample(eligible, N)
    first = ['A'] * (N // 2) + ['B'] * (N - N // 2)
    rng.shuffle(first)
    frozen = json.loads((toxic.OUT / 'oracle-config.json').read_text())
    assert frozen['system_prompt'] == PROMPTS['A']
    assert frozen['request_config'] == toxic.CONFIG
    assert PROMPTS['B'].replace(ADDENDUM, '') == PROMPTS['A'] and PROMPTS['B'] != PROMPTS['A']
    plan = {
        'pool': POOL, 'population': len(population), 'eligible': len(eligible), 'selected': N,
        'seed': SEED, 'excluded_published_examples': sorted(seen), 'sampling': 'uniform without replacement',
        'prompts': PROMPTS, 'config': toxic.CONFIG, 'endpoint': api.API, 'max_attempts': MAX_ATTEMPTS,
        'design': 'Both arms freshly called on the same comment; balanced randomized first arm within pairs.',
        'metrics': ['precision', 'recall', 'fpr'], 'primary_comparison': 'B minus A against MTEB binary labels',
        'uncertainty': '20000 paired row-level bootstrap draws, 95% percentile intervals',
        'bootstrap_seed': BOOTSTRAP_SEED,
        'sample': [{'row_id': r['row_id'], 'content_hash': r['content_hash'], 'first': arm}
                   for r, arm in zip(rows, first)],
    }
    path = OUT / 'plan.json'
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError('Frozen sample or prompts differ from the existing run.')
    else:
        save(path, plan)
    return rows, first


def payload(row, arm):
    body = toxic.request_for(row)
    body['messages'][0]['content'] = PROMPTS[arm]
    return body


def attempt_paths(row, arm):
    identifier = row['row_id'].rsplit('/', 1)[-1]
    return [OUT / 'attempts' / arm / f'{identifier}-{i}.json' for i in range(1, MAX_ATTEMPTS + 1)]


def prediction(record):
    if record['http_status'] == 200 and 'response' in record:
        try:
            return api.inspect_response(record['response'])['prediction']
        except (KeyError, TypeError, ValueError, IndexError):
            return None
    return None


def run(rows, first):
    key = os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    if not key.strip():
        raise ValueError('A DeepSeek API key is required for live classification.')
    stopped = threading.Event()
    local = threading.local()

    def classify(row, arm):
        body = payload(row, arm)
        request_hash = api.digest(body)
        for attempt, path in enumerate(attempt_paths(row, arm), start=1):
            if path.exists():
                record = json.loads(path.read_text())
                assert record['request_hash'] == request_hash and record['row_id'] == row['row_id']
            else:
                if stopped.is_set():
                    return False
                if not hasattr(local, 'session'):
                    local.session = requests.Session()
                record = {'row_id': row['row_id'], 'arm': arm, 'attempt': attempt, 'request_hash': request_hash,
                          'content_hash': row['content_hash'], 'sent_at_utc': api.now(), 'http_status': None}
                try:
                    response = local.session.post(api.API, json=body, headers={'Authorization': 'Bearer ' + key},
                                                  timeout=(10, 60), allow_redirects=False)
                    record['http_status'] = response.status_code
                    if response.status_code == 200:
                        record['response'] = response.json()
                except (requests.RequestException, ValueError) as exc:
                    record['error_type'] = type(exc).__name__
                save(path, record)
            if prediction(record) is not None:
                return True
            if record['http_status'] in (400, 401, 402, 403, 404):
                stopped.set()
                raise RuntimeError(f"DeepSeek returned HTTP {record['http_status']} for arm {arm}.")
            if attempt < MAX_ATTEMPTS:
                time.sleep(1)
        return False

    def pair(row, first_arm):
        second_arm = 'B' if first_arm == 'A' else 'A'
        done = [classify(row, arm) for arm in (first_arm, second_arm)]
        return all(done)

    # One paired preflight catches auth and account errors before enabling concurrency.
    paired = int(pair(rows[0], first[0]))
    print('First pair processed.', flush=True)
    with ThreadPoolExecutor(max_workers=40) as pool:
        futures = [pool.submit(pair, row, arm) for row, arm in zip(rows[1:], first[1:])]
        for finished, future in enumerate(as_completed(futures), start=2):
            paired += int(future.result())
            if finished % 300 == 0:
                print(f'{finished}/{N} pairs processed, {paired} valid pairs.', flush=True)
    print(f'Run finished with {paired}/{N} valid pairs.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    action = parser.parse_args().action
    rows, order = prepare()
    if action == 'run':
        with (OUT / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(rows, order)
    else:
        print(f'Frozen {N} pairs and both prompts in {OUT.name}/plan.json.')
