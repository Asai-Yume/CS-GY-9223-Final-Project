# Cross-dataset 初步结果：哪些地方省钱，哪些地方失败

更新：2026-12-09。新增DBpedia plant与Toxic Conversations的真实实验已完成并核验。当前共有DBpedia（film /plant）与Civil Comments（toxic）两个dataset families；Jigsaw threat与Jev仍未接入。

## 这轮做了什么

- Plant：10k /50k，各跑1%和0.1% positives，共4个settings。
- Toxic Conversations：natural10k与去重后的49,880；另跑10k /40k ×1% /0.1%，共6个settings。
- 每组比较Full DeepSeek scan、Random LR、NN LR。Training budget固定1,000，LR /routing /audit沿用原配置。
- 训练、选examples都由程序执行，没有human /Codex curator。Full scans是真实API调用；proxy policies使用真实cache回放，并按自己访问的rows计费。
- 两个task各留20k独立evaluation，单独测LR；最终quality在完整query pool上测，不混为一项。

## Plant：找到明确的payoff，也找到边界

| Query rows / positives | Full scan CNY | Random CNY | NN CNY | NN API savings | NN final Precision / Recall | NN census |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 10,000 / 1.0% | 1.8827 | 1.1928 | 1.0982 | 41.67% | 100.00% / 99.00% | 0/100 |
| 50,000 / 1.0% | 9.4218 | 4.0595 | 2.9345 | 68.85% | 99.80% / 99.22% | 0/100 |
| 10,000 / 0.1% | 1.8839 | 1.8839 | 1.8839 | 0.00% | 100.00% / 100.00% | 100/100 |
| 50,000 / 0.1% | 9.4248 | 9.0668 | 8.3727 | 11.16% | 98.04% / 100.00% | 40/100 |

上表Random /NN +routing /audit的所有primary runs都满足原90% /90% targets。但“达标”不等于“省钱”：10k /0.1%中，NN每个seed都找到10个oracle positives，当前audit schedule仍检查了全表。50k /0.1%的NN平均省11.16%，其中40/100个runs仍为census，不能说每次都省。

## Toxic Conversations：当前oracle先遇到quality限制

| Query rows / reference positives | DeepSeek says yes | Full Precision / Recall | NN final Precision / Recall | NN nominal API savings | 达到P/R targets |
| --- | ---: | --- | --- | ---: | ---: |
| 10,000 / 7.970% | 3,788 | 17.82% / 84.69% | 18.03% / 84.30% | 5.25% | 0/100 |
| 49,880 / 7.941% | 18,995 | 17.75% / 85.10% | 17.89% / 84.64% | 4.78% | 0/100 |
| 10,000 / 1.000% | 3,436 | 2.47% / 85.00% | 2.48% / 83.83% | 5.07% | 0/100 |
| 40,000 / 1.000% | 13,809 | 2.44% / 84.25% | 2.47% / 83.69% | 4.77% | 0/100 |
| 10,000 / 0.100% | 3,393 | 0.27% / 90.00% | 0.27% / 90.00% | 4.72% | 0/100 |
| 40,000 / 0.100% | 13,624 | 0.26% / 87.50% | 0.26% / 87.03% | 4.36% | 0/100 |

原text与labels对应关系已逐条核验。当前prompt /DeepSeek配置和dataset reference存在大量分歧，因此Full scan自身、Random、NN都不满足quality要求。几%的nominal savings不能写成成功payoff。

尤其要区分：reference positives很rare，但DeepSeek可能仍大量回答yes。Sampler找到的“training positives”是DeepSeek的yes；audit保证也相对这个oracle。本轮没有根据坏结果修改task definition或选一个更好看的prompt。只有一条非yes/no格式异常用了明确文本边界的retry，保留原响应和额外费用，详见Toxic报告。

## 对research question的支持

现在已经有两种不同的failure evidence：plant展示了在当前audit schedule下，rare positives可能使certification消耗掉savings；Toxic展示了oracle与reference分歧很大时，通过oracle-relative audit也不能推出reference quality达标。所以最终结果应同时报告LR本身、最终quality、分阶段cost和oracle自身quality。

这轮是固定budget1,000的transfer check，尚未在新tasks展开19档budget grid；不声称NN是所有tasks中的最优method，也不把这些API savings当作完整monetary savings。

## 费用、核验与文件

- 新增真实labels：100,330条unique query records。
- 新增已知API usage cost：¥18.041695。Plant ¥9.506066；Toxic ¥8.535629。
- API attempts：100,347。其中16次HTTP失败的billing unknown，按原ledger保守预留¥0.051756；1次format retry及原格式失败的usage均已计入上述已知费用。
- Model attempts：100，fit成功95；policy replays：4,200，其中primary 4,000。失败runs未删除。
- Data checks、LR coefficients /predictions、row-level final outputs、audit selections、stage costs均已独立核验。
- Local compute没有完整计价；proxy cost使用recorded usage回放，live API缓存命中和latency可能不同。
- 原Windows ZIP未重新打包；本次新结果在当前workspace与以下MD中。

- [Plant详细报告](experiments/plant-payoff-report.md)
- [Toxic详细报告](experiments/toxic-payoff-report.md)
- [Plant图 · quality-cost.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip)
- [Toxic图 · quality-cost.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip)
- [组员文件需求](cross-dataset-start.md)
