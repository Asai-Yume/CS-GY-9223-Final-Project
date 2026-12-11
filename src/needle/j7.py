"""J7 replay with Jev as the oracle on the 45 J3/J4 cells."""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .cache import read_cache
from .config import CACHE, LABEL_CACHE, REPORTS
from .j3 import cells, load_embedding, _noul_map, _pool_for
from .j6 import run_s2s3, run_s4
from .tables import make_table


def rho_from_counts(tp: int, fp: int) -> float:
    """Labeler false yeses / true yeses, both judged against gold."""
    return float(fp) / float(tp) if tp else float("nan")


def rho_bin(rho: float) -> str:
    if np.isnan(rho):
        return "unknown"
    if rho < 1:
        return "rho<1"
    if rho < 9:
        return "1<=rho<9"
    return "rho>=9"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--time-one", action="store_true")
    parser.add_argument("--out", default=str(REPORTS / "j7_runs.parquet"))
    args = parser.parse_args(argv)
    cache = read_cache(LABEL_CACHE / "jev.parquet")
    cache = cache[(cache["run"] == 1) & (cache["status"] == "ok")]
    noul = _noul_map(cache)
    all_cells = cells()
    if args.limit:
        all_cells = all_cells[: args.limit]
    pools, vecs, idxs = {}, {}, {}
    for c in all_cells:
        if c.dataset not in vecs:
            vecs[c.dataset], _, idxs[c.dataset] = load_embedding(c.dataset)
        pools[(c.dataset, c.filter_id)] = _pool_for(c.dataset, c.filter_id, cache, noul)
    for c in all_cells:
        for ts in range(5):
            t = make_table(c.dataset, c.filter_id, c.p, c.N, ts, pool=pools[(c.dataset, c.filter_id)])
            if t is None:
                raise RuntimeError(f"infeasible {c.filter_id} {c.p} {ts}")
            v = noul[c.filter_id].reindex(t.frame["row_id"].astype(str))
            if v.isna().any():
                raise RuntimeError(f"missing Jev labels {c.filter_id} {c.p} seed {ts}: {int(v.isna().sum())}")
    fv = np.load(CACHE / "embeddings" / "filter_texts.npy").astype(np.float32)
    fids = [str(x) for x in np.load(CACHE / "embeddings" / "filter_texts_ids.npy", allow_pickle=False)]
    fmap = {k: fv[i] for i, k in enumerate(fids)}
    rows = []
    start = time.perf_counter()
    for ci, cell in enumerate(all_cells, 1):
        vec, index = vecs[cell.dataset], idxs[cell.dataset]
        pool = pools[(cell.dataset, cell.filter_id)]
        t0 = time.perf_counter()
        for ts in range(5):
            table = make_table(cell.dataset, cell.filter_id, cell.p, cell.N, ts, pool=pool)
            frame = table.frame
            pos = index.reindex(frame.row_id.astype(str)).to_numpy().astype(np.int64)
            X = np.asarray(vec[pos], dtype=np.float32)
            jy = noul[cell.filter_id].reindex(frame.row_id.astype(str)).to_numpy()
            if np.isnan(jy).any():
                raise RuntimeError("missing Jev label")
            jy = (jy >= 0.5).astype(np.int8)
            gold_col = {"dbpedia.film": "gold_film", "dbpedia.organism": "gold_organism",
                        "jigsaw.threat": "gold_threat", "toxic.toxic": "gold_toxic"}.get(
                cell.filter_id, "gold_" + cell.filter_id.split(".")[-1])
            gy = frame[gold_col].to_numpy(np.int8)
            for rs in range(20):
                rows += run_s2s3(cell, X, jy, gy, ts, rs, 200)
                rows += run_s2s3(cell, X, jy, gy, ts, rs, 1000)
            sim = X @ fmap[cell.filter_id]
            for rs in range(4):
                rows += run_s4(cell, X, jy, gy, sim, ts, rs)
        dt = time.perf_counter() - t0
        print(f"[{ci}/{len(all_cells)}] {cell.filter_id} p={cell.p} N={cell.N} rows={len(rows)} cell_s={dt:.1f} elapsed={time.perf_counter()-start:.0f}s", flush=True)
        pd.DataFrame(rows).to_parquet(args.out, index=False)
        if args.time_one:
            break
    print(f"wrote {args.out}: {len(rows)} rows; elapsed={time.perf_counter()-start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
