# TradingSystem-2.0（交易系统 2.0 · `ts2`）

双赛道统一的深模块量化研究、回测审计与本地离线模拟盘系统（严格只读消费上游 SHA256 校验归档数据，零实盘交易私钥，全实验批次不可变登记与 `--replica` 逐字节复现核验）。

## 核心架构

- **`ts2.data`（时点因果只读数据底座）**：A 股全套行情/完整 OHLCV/财报/股本/申万时点行业/证监会 CSRC 时点行业（`r3_sector`）/直接现金流量表公告库（`r3_filings`）/三大指数/CH-3 因子/三大宽基 ETF（`510300`/`510500`/`512100`）/全市场逐笔现金分红（`r6_dividend`）/调仓日 5 分钟未复权 K 线（`r5_bars`，469 文件组合 SHA256 校验）加载；Binance USD-M 多周期 K 线（含真实 `taker_buy_volume` / `trade_count`）与 8h `fundingRate` `.CHECKSUM` 校验加载，以及 `1h → 4h/1d` 完备桶严格因果重采样（`ingest_contract` 同时校验 `1h` K 线与 `fundingRate` 防重叠；TS 3.0 首次真实加密独立封存集 `crypto:2025-05..2026-11` 已一次性评估并登记消耗账本，真实裁决 **`HOLDOUT_DEGRADED`**，见 [2026-12-27.md](docs/LOGS/2026-12-27.md)）。
- **`ts2.equities`（赛道 A：A 股异构正交多因子 2.0）**：
  - 横截面 OLS 残差去共线与双估值锚融合（全配方 `VIF < 1.5`）；
  - `20-50`、`50-100`、`100-200`、`200-500` 亿异构配方 + 10 交易日双周频快变量层 + **二梯队储备因子库（`f_no_dilution_ortho` 净回购缩股、`f_vwap_dev_ortho` VWAP 成本支撑、`f_abn_turn_ortho` 异常换手降温）RankIC HAC 与税后消融（`factor-expand`）**；
  - 持仓状态感知的**仅新开仓隔夜跳空过滤**（`entry_gap`）、未复权整手 `1% ADV` 容量排队执行、**T+1 调仓日内 5 分钟拆单算法（Open / 早盘 TWAP / 全日 VWAP / 尾盘 TWAP）真实滑点审计（`ashare-5m-exec`）** 与 **FIFO 差别化股息红利税（20%/10%/0%）真实损耗审计**；
  - 60 日滚动 OLS 动态 Beta 单/双指数（中证 500 `IC` + 中证 1000 `IM`）对冲、风格断裂实质降敞口、下行非对称风控叠层、**200万–4000万 200 元/点离散整手期指 vs 宽基 ETF 融券对冲现实审计**、**正交现金派息意愿因子（`f_div_payout_ortho`）税后消融**、**跨财报源（`quarter` vs `r3_filings` 直接现金流）× 跨行业分类（申万 vs 证监会 CSRC）2×2 税后结构稳健性审计（`structural-invariance`）**及百万至亿元级容量压力测试。
- **`ts2.intraday`（赛道 B：多品种价格行为、微观订单流与套利消融台）**：
  - Al Brooks 5 周期分类与 `>= 3 ATR` 空间门控、零前视冻结价值区（Frozen VP）、三层 CVD 背离与同源订单流单票聚合器；
  - 被动挂单 Maker（2.0 bps）与主动吃单 Taker（7.5 bps）费率区分、`RR1 ∈ [1.0, 1.5]` 仅调止损、TP1 平半仓锁原位止损博 TP2；
  - 无固定止盈封顶的 4H 唐奇安趋势 + 吊灯移动止损微观门控（`trend_4h_micro`，12 组二维参数邻域 1x/2x 全网格 100% 盈利高原）、跨周期 `4H+1H` 微观回踩 Maker 混合执行、**15m 震荡区间冻结价值区边缘双边被动 Maker 限价均值回归（`maker_reversal`）**、**1H 滚动分位数多尺度时序动量/波动率突破证伪对照（`ts_momentum`）**、双腿真实摩擦 8H 资金费率套利（`funding_carry_8h`）及 **BTC+ETH 因果反波动率趋势套利自适应核心（`MULTI/4h/vol_adaptive_core`）**。
- **`ts2.risk` & `ts2.audit` & `ts2.desk`（跨赛道风控网关、独立审计与本地模拟盘）**：
  - 周末复利无损跨资产对齐、5% 对角收缩协方差 6 种资金配置器（`hrp` / `inverse_vol` / `risk_parity` / `equal` / `mean_variance` / `kelly`）、**双机构风险预算核心与 2,000 次环形区块自助 VaR/CVaR 尾部风险压测（`production-gate`）**及 `RiskGuard` 硬风控网关；
  - Newey-West HAC、任意相关 Benjamini-Yekutieli FDR、PSR/DSR、CSCV PBO 过拟合概率、**Carino 四因子水下回撤正交解剖与四大历史危机压力矩阵（`drawdown-anatomy`）** 及独立 `verify --replica` / `doctor` 全局防篡改自检；
  - 本地离线整手模拟盘（含 `IC`/`IM` 期指整手空头时点因果核算、`paper-mark` 联合盯市、`paper-roll` 跨期逐日滚动回放与 `briefing` 双赛道一键因果简报）、**主/复现 SHA256 自动配对折叠 + 置顶旗舰记分卡 + 净值/水下回撤双 SVG** 暗色 HTML 研究门户及 GitHub Actions 离线契约 CI。

## 快速开始

```powershell
# 运行全量自动化回归测试
python -m pytest -v

# 全局只读上游 SHA256、实验完整性与离线安全边界自检 / 未来封存集准入校验
python -m ts2.cli doctor
python -m ts2.cli check-ingest-readiness
python -m ts2.cli sync-crypto-holdout --months 2025-05 2025-06 --dry-run
python -m ts2.cli eval-crypto-holdout data_staging/crypto_holdout --replica
python -m ts2.cli shadow-init paper_desk/shadow_crypto --strategy MULTI/4h/vol_adaptive_core
python -m ts2.cli shadow-report paper_desk/shadow_crypto

# 赛道 A：A 股异构正交多因子 2.0 + 双指数对冲研究 / 容量压力测试 / 红利税与离散整手期指现实审计
python -m ts2.cli equities-study
python -m ts2.cli capacity-stress
python -m ts2.cli hedge-reality
python -m ts2.cli dividend-ablate
python -m ts2.cli factor-expand
python -m ts2.cli ashare-5m-exec
python -m ts2.cli structural-invariance
python -m ts2.cli st-delist-audit
python -m ts2.cli quote-reconcile-audit
python -m ts2.cli factor-decay-audit
python -m ts2.cli factor-corr-audit --replica
python -m ts2.cli pillar2-alpha-audit --replica
python -m ts2.cli reversal-cooling-audit --replica
python -m ts2.cli turnover-frontier
python -m ts2.cli regime-diagnostics
python -m ts2.cli neutral-enhance
python -m ts2.cli neutral-overlay-audit
python -m ts2.cli sector-concentration-audit
python -m ts2.cli rebalance-timing-audit
python -m ts2.cli weight-perturbation-audit
python -m ts2.cli ashare-exec-stress
python -m ts2.cli basis-stress-audit
python -m ts2.cli band-attribution-audit --replica
python -m ts2.cli check-config-lock
python -m ts2.cli paper-reconcile

# 赛道 B：16 个月 4H/1D 微观结构消融 + 二维参数高原与多币核心 + 8H 套利压力审计 + 跨周期 4H+1H 微观回踩 Maker 混合执行
python -m ts2.cli intraday-ablate --symbols BTCUSDT ETHUSDT --interval 4h --include-carry --include-trend
python -m ts2.cli intraday-robustness
python -m ts2.cli intraday-carry-stress
python -m ts2.cli intraday-exec-stress
python -m ts2.cli intraday-blend-sensitivity
python -m ts2.cli intraday-trade-diagnostics --replica
python -m ts2.cli intraday-seasonality-audit --replica
python -m ts2.cli sync-crypto-universe --max-workers 8
python -m ts2.cli crypto-universe-audit --replica
python -m ts2.cli exec-tca-audit --replica
python -m ts2.cli event-radar-audit --replica
python -m ts2.cli intraday-mtf-exec
python -m ts2.cli intraday-15m-maker
python -m ts2.cli intraday-ts-momentum

# 本地离线模拟盘：单点整手调仓 + 联合盯市 + 多期连续逐日滚动对账回放 + 双赛道联合简报
python -m ts2.cli paper-init paper_desk/dual_2000w --preset ts2_all4_dual_hedged_ic_im --capital 20000000
python -m ts2.cli paper-plan paper_desk/dual_2000w --date 2026-08-31 --apply-fills
python -m ts2.cli paper-mark paper_desk/dual_2000w --date 2026-09-30
python -m ts2.cli paper-roll paper_desk/ts2_2026_walkforward_2000w --start 2026-01-01 --end 2026-09-30 --capital 20000000 --accrue-rf-cash
python -m ts2.cli paper-report paper_desk/ts2_2026_walkforward_2000w
python -m ts2.cli crypto-paper-roll paper_desk/ts2_crypto_16m_100k --capital 100000 --cost-mult 1.0
python -m ts2.cli joint-paper-roll paper_desk/ts2_joint_hrp_2000w --method hrp --capital 20000000 --cost-mult 1.0
python -m ts2.cli crypto-signal-board
python -m ts2.cli briefing --date 2026-09-30
python -m ts2.cli export-dossier
python -m ts2.cli audit-all
python -m ts2.cli status-summary --strict
python -m ts2.cli daily-ops --date 2026-09-30

# 跨资产组合风控网关、税后实盘风险网关、Carino 四因子回撤解剖与离线研究总门户
python -m ts2.cli production-gate
python -m ts2.cli joint-stress-audit
python -m ts2.cli joint-scale-audit
python -m ts2.cli joint-rebal-audit --replica
python -m ts2.cli drift-monitor
python -m ts2.cli calendar-report
python -m ts2.cli export-audit-bundle
python -m ts2.cli verify-audit-bundle paper_desk/bundles/<BUNDLE>.zip
python -m ts2.cli portfolio-gate --equities-exp experiments/<EQ_UUID> --intraday-exp experiments/<IN_UUID>
python -m ts2.cli drawdown-anatomy --equities-exp experiments/<EQ_UUID> --intraday-exp experiments/<IN_UUID> --gate-exp experiments/<GATE_UUID>
python -m ts2.cli portal
```

## 文档索引

- [三仓有效因子与指标溯源蓝图](docs/EFFECTIVE_FACTORS_AND_INDICATORS.md)
- [双线统一深模块架构设计](docs/ARCHITECTURE_2_0.md)
- [系统技术规范 (`SYSTEM_SPEC_2_0`)](docs/SPEC/SYSTEM_SPEC_2_0.md)
- [工程目录与命令导航](docs/PROJECT_STRUCTURE.md)
- [离线研究与防过拟合协议](docs/RESEARCH_PROTOCOL_2_0.md)
- [阶段实证与双跑审计日志](docs/LOGS/)
