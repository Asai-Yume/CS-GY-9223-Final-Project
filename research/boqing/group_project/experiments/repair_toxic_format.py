"""Apply the recorded one-retry format policy without consulting any labels."""
import getpass
import json
import os
import time

import toxic_experiment as p
import deepseek_smoke as s
from scan_toxic import cost_for


def main():
    records = [(path, json.loads(path.read_text())) for path in (p.OUT / 'cache').glob('*.json')]
    pending = [(path, r) for path, r in records if 'prediction' not in r]
    if not pending:
        print('No unresolved format failures; no API call.'); return
    assert len(pending) == 1 and not (p.OUT / 'format-repair-ledger.json').exists(), \
        'This recovery is scoped to the inspected single failure; preserve existing ledgers for further review.'
    rows = {r['row_id']: r for r in p.rows_for('natural/all-train')}
    policy = json.loads((p.OUT / 'format-repair-policy.json').read_text())
    assert policy['max_repairs_per_row'] == 1 and not policy['reference_labels_used_for_repair']
    spent = sum(r.get('cost_cny', 0) for _, r in records)
    key = os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    for path, record in pending:
        assert 'format_repair' not in record, 'A failed repair requires review; do not silently retry.'
        row = rows[record['row_id']]
        assert record['request_hash'] == s.digest(p.request_for(row))
        original = record['response']; usage = original['usage']
        assert not original['choices'][0]['message'].get('reasoning_content')
        assert not usage.get('completion_tokens_details', {}).get('reasoning_tokens', 0)
        assert usage['prompt_cache_hit_tokens'] + usage['prompt_cache_miss_tokens'] == usage['prompt_tokens']
        assert usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens']
        assert original['choices'][0]['finish_reason'] == 'length' or original['choices'][0]['message']['content'].strip().lower() not in ['yes', 'no']
        payload = p.repair_request_for(row)
        allowance = (len(json.dumps(payload).encode()) + 512) * 2 / 1e6 + 8 * 8 / 1e6
        assert spent + allowance <= policy['api_cap_cny']
        before = time.perf_counter(); sent = s.now()
        # No automatic retry on network errors; preserve a billing-unknown ledger.
        try:
            response = s.fetch_json(s.API, payload, key)
        except Exception as exc:
            s.save(p.OUT / 'format-repair-network-failure.json', {
                'at_utc': sent, 'row_id': row['row_id'], 'error_type': type(exc).__name__,
                'http_status': getattr(exc, 'code', None), 'billing': 'unknown',
                'conservative_reservation_cny': allowance})
            raise RuntimeError('Format retry network failure retained; no automatic retry.') from None
        cost, window = cost_for(response)
        original_cost = record['cost_cny']
        repair = {'request': payload, 'request_hash': s.digest(payload), 'response': response,
                  'cost_cny': cost, 'pricing_window': window, 'sent_at_utc': sent,
                  'latency_seconds': time.perf_counter() - before}
        record.update({'primary_cost_cny': original_cost, 'cost_cny': original_cost + cost,
                       'format_repair': repair})
        s.save(path, record)
        result = s.inspect_response(response)
        record.update({'prediction': result['prediction'], 'label_origin': 'one_format_repair'})
        s.save(path, record)
        s.save(p.OUT / 'format-repair-ledger.json', {
            'at_utc': s.now(), 'new_requests': 1, 'known_new_cost_cny': cost,
            'primary_failed_format_cost_cny': original_cost, 'row_id': row['row_id'],
            'primary_response_preserved': True, 'reference_labels_consulted': False,
            'request_hash': repair['request_hash'], 'repair_policy_sha256': p.sha(p.OUT / 'format-repair-policy.json')})
        spent += cost
        print('Resolved format error for', row['row_id'], '; extra API CNY', cost, flush=True)
    key = None


if __name__ == '__main__':
    main()
