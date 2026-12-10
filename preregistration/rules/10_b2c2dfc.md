<!-- Verbatim section of docs/13-llada-base.md as of commit b2c2dfceaf1876024c5181ffcb9f5ffa029006ed (original language: Chinese; cluster paths shortened to <cluster>). -->
<!-- Commit time 2026-12-03T18:46:19+08:00 = 2026-12-03T10:46:19Z; first seen on GitHub (push event, server time) by 2026-12-03T10:47:33Z. -->
<!-- Commit message: Report: T 0.95 comparisons removed (incl. the mixed-temperature rule C pair), detailed method flowchart, explicit final conclusion; rule C alone at T 0.9 queued for a clean judge comparison -->

### 2026-12-03：报告只保留 T 0.9 的比较；补跑规则 C 单独 T 0.9

报告和图里删掉所有 T 0.95 的比较（第 1–3 轮，以及第 5 轮 rcAe-T0.9-s1 对 C96-s1：C96 是 T 0.95，混合温度）。"回头改胜过把同样的前向
用在草稿上"因此暂无 T 0.9 证据：已排 `C96e-T0.9` 3 个种子（24 个分片，主队列最前，备份 `items_main.txt.before_c96e_20261203`），
跑完做 rcAe-T0.9 对 C96e-T0.9 的 Claude 盲评。报告的方法图换成细化流程图（`fig1_method_detail.png`），加了 Final conclusion 一节。
