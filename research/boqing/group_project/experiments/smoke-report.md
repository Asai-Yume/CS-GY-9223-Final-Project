# DeepSeek initial smoke check

Run date：2026-12-07（Asia/Shanghai）。Status：**100-row live smoke + offline replay 已完成**。本轮使用真实 API；尚未完成 10k Full scan / LR / audit / Jev comparison。

## 做了什么

- 使用 DBpedia-14 train split 的 100 条 unique rows，10 条 Film、90 条其他 classes；固定 slice + shuffle seed 11。它是 10% prevalence 的 engineering sample，不是主实验的 1% rare-positive pool。
- 官方 model-list authentication 通过；调用 `deepseek-flash`，显式 `thinking.type=disabled`、`temperature=0`、`max_tokens=8`。
- 先运行 5 条，再 resume 其余 95 条；总共 100 个 classification requests，没有 automatic retries 或 failed requests。
- Prompt 只含 predicate 与 title / description；reference labels 单独存放。100 个 row IDs、text hashes 和 response IDs 唯一，inputs manifest 和 request hashes 已核对。

## 实测结果

| Check / metric | Result |
| --- | --- |
| Completed predictions | 100 / 100 |
| Strict yes/no + non-thinking output checks | 100 / 100 passed |
| Reference confusion matrix | TP=10、TN=90、FP=0、FN=0 |
| Input tokens | 17,198 |
| Output tokens | 100 |
| API prefix-cache hit / miss tokens | 0 / 17,198 |
| Usage-based off-peak API cost，按用户指定的 CNY 价目 | ¥0.017598 |
| Same usage at peak CNY list price | ¥0.035196 |
| Sum of live request durations | 159.25 seconds |
| Median / p95 request latency | 1.582 / 1.729 seconds |
| Offline replay | 100 local cache hits，0 new API calls，¥0 incremental API cost |

所有 response 的 API created timestamps 位于 UTC 2026-12-07 00:19:56 至 2026-12-07 00:23:00，均处于官方 off-peak 时间段。CNY 数值按实际 usage 和 [DeepSeek 中国区 list prices](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 计算，**没有读取或核对 account invoice**，不包含 local compute。原始 USD summaries 保留；[CNY valuation · cny-cost-estimate.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip) 是新增的 token-based 计算，没有重新调用 API。

本轮 **API prefix-cache hit tokens = 0**。这是 observed result；没有验证服务端 prefix-cache optimization 成功。官方 [Context Caching](https://api-docs.deepseek.com/guides/kv_cache/) 说明 cache 是 best-effort，不能仅因使用同一 system prompt 就假定命中。具体 zero-hit 原因未定位；后续 budget 暂按 uncached input 估算，不为提高 hit rate 盲目添加 prompt padding。

Local result cache 已验证有效：100 条已获取的 labels 可直接复用，不重新调用 API。全体 cached responses 的历史 usage 仍保留在 replay summary 中；它不是 replay 新产生的费用。

## 这些结果能支撑什么

它验证了 API authentication、data / label mapping、yes/no parser、non-thinking configuration、usage accounting 和 local cache reuse。离线异常检查也确认 malformed answers、truncated completions、unexpected reasoning 和 inconsistent usage 会被拒绝。

100 条全部与 reference 一致，**仅描述这批 selected examples**。Observed 0 FP 的 denominator 是 90 negatives；不能断言真实 FPR=0，也不能据此声称已达到 90% precision / recall certification。10 个 positives、10% prevalence 不能支撑 rare-positive 或 cost-payoff 结论。

## 下一步

构建正式 development query pool：DBpedia film，N=10k、positive prevalence=1%，固定 negative-class mixture、row IDs 和 text hashes。之后在同一 pool 上完成 Full DeepSeek vs Random LR，并计入 audit / fallback cost。当前尚无 LR / audit / fallback implementation；Jev 仍等待 teammate 的同协议 outputs 或 TypeSafe access。

## 文件

- [Runner 与复用说明](README.md)
- [Live summary · live-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip)
- [Offline replay summary · replay-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip)
- [Independent artifact verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip)
- Row-level predictions（本地底稿）
- [Oracle config / pricing snapshot · oracle-config.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip)

Key 未保存到代码、raw responses、data、cache 或文档；credential-pattern scan 已检查本轮 experiment files。
