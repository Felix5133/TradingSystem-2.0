# 交易系统 2.0（`ts2`）工程结构与深模块导航

本目录（`d:\交易系统2.0`）实现双赛道统一的深模块量化研究、回测审计与本地离线模拟盘系统 `ts2`，严格以只读方式消费上游 SHA256 校验归档数据，零外部网络依赖、零实盘私钥、全实验批次不可变登记与 `--replica` 双跑逐字节复现。

## 1. 顶层目录布局（截至 v3.0-alpha 阶段 1）

```text
d:\交易系统2.0\
├── .github/workflows/ci.yml          # GitHub Actions 离线安全边界与合成契约矩阵 CI (Python 3.10 / 3.12, actions@v6)
├── AGENTS.md                         # 仓库离线安全边界、只读上游与不可变实验工作规则
├── README.md                         # 仓库总览、快速开始与文档索引
├── pyproject.toml                    # Python >= 3.10 包声明、依赖与 pytest 配置
├── ts2/                              # 核心深模块源码包
│   ├── __init__.py
│   ├── config.py                     # 只读上游路径契约、交易摩擦常数与安全不变量 (DEPLOYABLE=False)
│   ├── cli.py                        # 统一 72 子命令入口 (新增 event-radar-audit 等 TS 3.0 命令)
│   ├── data/                         # 共享深模块 1：时点因果只读数据底座 (CausalStore)
│   │   ├── ashare.py                 # A 股行情/完整 OHLCV/财报/股本/申万行业/三大指数/CH-3/三大宽基 ETF/现金分红双层 SHA256 加载
│   │   ├── intraday.py               # Binance USD-M 多周期 K 线 (taker_buy_volume/count)、8h 费率 .CHECKSUM 加载与 1h->4h/1d 完备桶重采样
│   │   ├── ingest_contract.py        # 未来未查看封存集 (Sealed Holdout) 只读准入契约与零样本重叠校验器
│   │   ├── binance_sync.py           # TS 3.0 Binance Vision 增量封存归档只读校验同步器 (data_staging/)
│   │   └── store.py                  # CausalStore 严格因果切片接口（杜绝未收盘高周期 K 线与同日/盘后公告前视）
│   ├── equities/                     # 赛道 A：A 股异构正交多因子 2.0 + 跳空过滤 + 期指/ETF 对冲 + 红利税与容量审计
│   │   ├── ortho.py                  # 横截面 OLS 残差正交化与分位数重排 + 样本加权 VIF 审计器 (VIF < 1.5)
│   │   ├── factors.py                # 四套正交主配方 (ts2_small_def3 / ts2_ortho_mid / ts2_ortho_large / ts2_biweekly_fast)
│   │   ├── portfolio.py              # 申万行业中性配额、持仓缓冲/加分、仅新开仓隔夜跳空剔除 (entry_gap) 与反波动率加权
│   │   ├── execution.py              # 未复权整手撮合、送转股本调整、T+1 涨跌停/停牌顺延、三段印花税 + 1% ADV 容量排队
│   │   ├── execution_stress_audit.py # A 股 7 档极端流动性/额外滑点/涨跌停收紧执行压力审计
│   │   ├── basis_stress_audit.py     # 期指贴水盈亏平衡与保证金率上调压力审计
│   │   ├── band_attribution_audit.py # 四市值带 Euler 风险贡献、LOBO、尾部相关跳升与双腿 IM/IC 超额归因审计
│   │   ├── hedge.py                  # 60 日滚动 OLS 动态 Beta 单/双指数 (IC+IM) 对冲、风格断裂实质降敞口与下行非对称叠层
│   │   ├── study.py                  # 2020–2026.09 全样本 16 策略研究、CH-3 HAC 归因与 PBO/BY-FDR 多重检验审计
│   │   ├── capacity.py               # 单档 100万–2500万 / 全四档 400万–1亿元真实整手与 1% ADV 排队容量压力测试
│   │   ├── hedging_reality.py        # FIFO 差别化股息红利税 (20%/10%/0%) 与 200万–4000万 200 元/点离散整手 IC/IM vs ETF 融券对冲审计
│   │   ├── dividend_alpha.py         # 严格时点因果 TTM 股息率与 OLS 正交现金派息意愿因子 (f_div_payout_ortho) 税后消融研究
│   │   ├── factor_expansion.py       # 二梯队储备因子 (净回购 f_no_dilution_ortho / VWAP 支撑 f_vwap_dev_ortho / 异常换手 f_abn_turn_ortho) RankIC HAC 与税后消融
│   │   ├── intraday_exec_audit.py    # A 股 2026 T+1 调仓日内 5 分钟拆单算法 (Open / 早盘 TWAP / 全日 VWAP / 尾盘 TWAP) 滑点与参与率审计
│   │   ├── structural_invariance.py  # 跨财报源 (quarter vs r3_filings 直接现金流) × 跨行业体系 (申万 vs 证监会 CSRC) 2×2 税后结构稳健性审计
│   │   ├── st_delist_audit.py        # A 股 ST 三源盲区交叉核验 (主面板 vs Qlib vs Baostock) 与极端退市核销 (-50%/-80%/-100%) 压力审计
│   │   ├── quote_reconcile.py        # A 股 2020–2025 月边界独立第三方行情 (boundary) 交叉对账与组合报价替换复核审计
│   │   ├── factor_decay.py           # A 股一梯队因子与总分多持有期 (1m/2m/3m/6m) RankIC 衰减与逐年稳定度审计
│   │   ├── factor_correlation_stability.py # A 股逐月×市值带 VIF 漂移、成对相关稳定性与覆盖率审计
│   │   ├── turnover_frontier.py      # A 股 9 组持仓宽度×留仓迟滞税后换手-成本帕累托前沿 (1x/2x/3x) 审计
│   │   ├── regime_diagnostics.py     # A 股严格滞后因果宏观/风格状态机、2026 CH-3 风格脱钩归因与条件 RankIC 审计
│   │   ├── neutral_risk_overlay.py   # A 股中性线 6 套严格因果风控叠层消融与 15bps 切换摩擦审计
│   │   ├── sector_concentration_audit.py # A 股 Top-8 申万行业 LOSO 剔除稳健性、有效持股数与单票归因审计
│   │   ├── rebalance_timing_audit.py # A 股月内四相位调仓运气与 T+1..T+5 执行延迟衰减审计
│   │   ├── weight_perturbation_audit.py # A 股 LOFO、零参数纯等权与 ±20% 权重扰动稳健性审计
│   │   └── neutral_allocator.py      # 税后离散整手跨市值带残差下行半波动率动态配权与滞后 CH-3 自由现金无风险计息增强
│   ├── intraday/                     # 赛道 B：多品种日内/波段价格行为 + 微观结构单票聚合 + 15m/1h/4h/8h 多机制研究台
│   │   ├── microstructure.py         # Al Brooks 5 周期/3 ATR 门控、零前视 Frozen VP、三层 CVD 背离、吸收/OFI/防撤单热力墙、期权 IV/RR25
│   │   ├── aggregator.py             # 同源订单流单票聚合器 (Single-Vote Flow Aggregator) 与 23 维宏平均经验卡相似度
│   │   ├── carry.py                  # 严格因果双腿真实摩擦 8h 资金费率套利引擎 (9/21 结算迟滞状态机，i 棒信号 i+1 棒成交)
│   │   ├── carry_stress.py           # 16m 8H 资金费率套利二维迟滞×冷却期高原网格与极端基差/负费率/ADL 黑天鹅压力审计
│   │   ├── exec_stress.py            # 16m 4H 微观趋势与多币核心 8 档执行退化/插针滑点压力审计
│   │   ├── blend_sensitivity.py      # 16m 跨币自适应混合层 48 组参数高原与静态零参数基准对照审计
│   │   ├── trade_diagnostics.py      # 赛道 B 逐笔交易级分布、去极值留存与 2,000 次蒙特卡洛路径重排压测
│   │   ├── funding_seasonality_audit.py # 赛道 B 24/7 UTC 4H 时段槽位、周末效应与亚欧美开仓会话归因审计
│   │   ├── trend.py                  # 无止盈封顶 4H 唐奇安趋势 + 吊灯移动止损 + 零前视微观结构门控引擎
│   │   ├── mtf_exec.py               # 跨周期 4H 微观趋势信号 + 1H 原生被动回踩限价 Maker 与主动订单流防踏空混合执行引擎
│   │   ├── maker_reversal.py         # 15m 震荡区间冻结价值区边缘拒绝 + 双边被动驻留 Maker 限价入场与冻结 POC 回归消融引擎
│   │   ├── ts_momentum.py            # 16m 1H 滚动分位数多尺度时序动量、波动率突破与三支柱核心证伪对照引擎
│   │   ├── engine.py                 # 因果 K 线撮合引擎 (被动 Maker 2bps vs 主动 Taker 7.5bps、RR1 仅调 SL、TP1 平半仓锁原位止损)
│   │   ├── deciders.py               # 参数化规则决策器与跨变体共享因果特征缓存
│   │   ├── ablation.py               # 1x / 2x 摩擦下多周期 (15m/1h/4h) 特征栈、4H 趋势与套利组合定量消融 + PBO/BY-FDR 审计
│   │   └── robustness.py             # 16 个月 4H 微观趋势 12 组二维参数邻域高原检验、三阶段状态分解与 BTC+ETH 反波动率自适应核心
│   ├── risk/                         # 共享深模块 2：收缩协方差跨策略资金配置、税后实盘风险网关与区块自助压测
│   │   ├── allocator.py              # 5% 对角收缩协方差 + 6 种配置器 (equal / inverse_vol / risk_parity / hrp / mean_variance / kelly)
│   │   ├── guard.py                  # RiskGuard 硬风控网关（单子策略上限、相关簇上限、波动率/尾部 CVaR 缩放与回撤熔断）
│   │   ├── joint_stress.py           # 跨赛道相关性归 1 与同步尾部危机确定性压力审计（裸组合 vs RiskGuard）
│   │   ├── joint_scale_audit.py      # 跨赛道 5 档资金规模 (2M..50M CNY) 期指 vs ETF 融券可执行性与起投门槛审计
│   │   ├── drift_monitor.py          # 四大旗舰严格因果滚动夏普/波动、下行 CUSUM 漂移与跨赛道相关监测
│   │   ├── event_radar.py            # TS 3.0 v3.4 离线双语事件风险雷达、否定词护栏、指数衰减与 SHA256 哈希链
│   │   ├── event_radar_audit.py      # TS 3.0 v3.4 A 股/加密真实历史事件因果反事实与 OMS 联动审计
│   │   ├── rebalance_friction_audit.py # 跨赛道再平衡频率/漂移带/划转摩擦与在途延迟压力审计
│   │   └── production_gate.py        # 跨赛道税后实盘口径网关 (1x/2x 联合摩擦、双机构预算核心与 2,000 次环形区块自助尾部风险压测)
│   ├── audit/                        # 共享深模块 3：不可变实验登记、独立复现核验、多重检验与回撤四因子解剖
│   │   ├── registry.py               # ExperimentRun 上下文（先写 protocol.json，结束封印 complete.json / 异常保留 failed.json）
│   │   ├── verify.py                 # 独立 SHA256 清单核验、零前视时序、净值费用恒等式与 --replica 双跑逐字节一致性核验
│   │   ├── ledger_audit.py           # 全量已封印实验与全部配对双跑独立深度审计 (audit-all)
│   │   ├── bundle_export.py          # 机构级自包含离线合规证据包打包与内存独立验包器
│   │   ├── config_lock.py            # 核心策略参数与安全红线防漂移锁校验器
│   │   ├── status_summary.py         # 全系统 7 项只读健康总览仪表板与 --strict 门禁
│   │   ├── holdout_eval.py           # TS 3.0 一次性 Sealed Holdout 评估网关与不可变消耗账本
│   │   ├── calendar_report.py        # 四大旗舰自然年×12月收益热力日历与水下恢复周期诊断报告
│   │   ├── stats.py                  # Newey-West HAC t 检验、Benjamini-Yekutieli FDR、PSR/DSR、CSCV PBO 与 CH-3 归因
│   │   ├── dossier.py                # 机构级一页式尽调白皮书生成器 (JSON / MD / 零外链暗色 HTML)
│   │   └── drawdown_anatomy.py       # Carino 对数平滑 Top-5 水下回撤四因子正交归因解剖与四大历史流动性/去杠杆危机压力矩阵
│   └── desk/                         # 共享深模块 4：本地离线模拟盘、联合盯市、连续滚动回放、跨赛道简报与双跑配对 HTML 门户
│       ├── paper.py                  # A 股整手调仓单、200 元/点 IC/IM 空头手数因果核算与 paper-mark 股票+期指日常联合盯市
│       ├── walkforward.py            # paper-roll 跨期连续整手调仓、期指换月损益现金结转、自由现金计息与逐日联合盯市回放器
│       ├── crypto_paper.py           # 赛道 B 离线加密模拟盘 (MULTI/4h/vol_adaptive_core) 滚动回放与暗色 HTML 看板
│       ├── crypto_board.py           # 赛道 B 15m/1h/4h 多周期只读微结构信号看板与零外链 HTML 报告
│       ├── joint_paper.py            # 跨赛道统一联合离线模拟盘 (production_gate + RiskGuard) 与暗色双 SVG 看板
│       ├── ops_pipeline.py           # 一键 5 步只读日终运营流水线 (doctor / briefing / board / dossier / portal)
│       ├── paper_reconcile.py        # 本地离线模拟盘 vs 封印研究回测逐日跟踪误差对账器
│       ├── shadow_book.py            # TS 3.0 追加式 SHA256 哈希链前向影子盘与暗色 HTML 看板
│       ├── briefing.py               # 双赛道时点因果联合研究与风控简报生成器 (Markdown + JSON，零外链)
│       └── portal.py                 # 双跑 SHA256 指纹自动折叠配对门户 (portal.html)、置顶旗舰记分卡与净值+水下回撤双 SVG 看板
├── tests/                            # 160 项覆盖阶段 1–30 深模块外部契约与防前视不变性的自动化回归测试
│   ├── test_phase1_data_and_audit.py
│   ├── test_phase2_equities.py
│   ├── test_phase3_intraday.py
│   ├── test_phase4_risk.py
│   ├── test_phase5_desk_and_cli.py
│   ├── test_phase6_v23_reality_and_mark.py
│   ├── test_phase7_v24_dividend_and_briefing.py
│   ├── test_phase8_v25_mtf_neutral_and_roll.py
│   ├── test_phase9_v26_anatomy_maker_and_portal.py
│   ├── test_phase10_v27_factors_5m_exec_and_tsmom.py
│   ├── test_phase11_v28_invariance_and_production_gate.py
│   ├── test_phase12_v29_st_carry_and_briefing.py
│   ├── test_phase13_v210_quote_reconcile_and_paper_dashboard.py
│   ├── test_phase14_v211_factor_decay_and_crypto_paper.py
│   ├── test_phase15_v212_joint_paper_and_turnover_frontier.py
│   ├── test_phase16_v213_regime_and_joint_stress.py
│   ├── test_phase17_v214_neutral_overlay_and_crypto_board.py
│   ├── test_phase18_v215_sector_loso_and_dossier.py
│   ├── test_phase19_v216_intraday_exec_stress.py
│   ├── test_phase20_v217_timing_and_daily_ops.py
│   ├── test_phase21_v218_weight_lofo_and_audit_all.py
│   ├── test_phase22_v219_blend_plateau_and_ingest_contract.py
│   ├── test_phase23_v220_joint_scale_and_calendar.py
│   ├── test_phase24_v221_drift_monitor_and_audit_bundle.py
│   ├── test_phase25_v222_ashare_exec_stress_and_paper_reconcile.py
│   ├── test_phase26_v223_basis_stress_and_config_lock.py
│   ├── test_phase27_v224_band_attribution_and_trade_diagnostics.py
│   ├── test_phase28_v225_rebal_friction_and_status_summary.py
│   ├── test_phase29_v226_factor_corr_and_seasonality.py
│   └── test_phase30_v30_holdout_sync_eval_and_shadow_book.py
│   ├── test_phase31_v31_pillar2_alpha.py
│   ├── test_phase32_v32_crypto_universe.py
│   ├── test_phase33_v33_oms_ems_tca.py
│   ├── test_phase33_v33_reversal_cooling.py
│   └── test_phase34_v34_event_radar.py
├── docs/                             # 因子蓝图、架构文档、技术规范与阶段审计日志
│   ├── EFFECTIVE_FACTORS_AND_INDICATORS.md
│   ├── ARCHITECTURE_2_0.md
│   ├── RESEARCH_PROTOCOL_2_0.md
│   ├── PROJECT_STRUCTURE.md
│   ├── SPEC/
│   │   └── SYSTEM_SPEC_2_0.md
│   └── LOGS/
│       ├── 2026-12-24.md
│       ├── 2026-12-25.md
│       ├── 2026-12-26.md
│       ├── 2026-12-27.md
│       └── 2026-12-28.md
├── experiments/                      # [Git 忽略本地产物] 不可变正式实验目录 (<UUID>/ + portal.html)
└── paper_desk/                       # [Git 忽略本地产物] 本地离线模拟盘账本、盯市历史与跨赛道联合简报
```

## 2. 全套 55 项 CLI 命令速查

```powershell
# 1. 运行全量 131 项单元与集成测试 / 全局只读上游 SHA256 与实验完整性自检 / 未来封存集准入校验 / 参数防漂移锁
python -m pytest -v
python -m ts2.cli doctor
python -m ts2.cli check-ingest-readiness

# 2. 赛道 A：正交多因子主研究 / 容量压测 / 红利税与离散期指现实审计 / 现金派息消融 / 二梯队因子扩展 / 5m 拆单审计 / 结构稳健性 / 中性现金增强
python -m ts2.cli equities-study
python -m ts2.cli capacity-stress
python -m ts2.cli hedge-reality
python -m ts2.cli dividend-ablate
python -m ts2.cli factor-expand
python -m ts2.cli pillar2-alpha-audit --replica
python -m ts2.cli reversal-cooling-audit --replica
python -m ts2.cli ashare-5m-exec
python -m ts2.cli structural-invariance
python -m ts2.cli st-delist-audit
python -m ts2.cli quote-reconcile-audit
python -m ts2.cli factor-decay-audit
python -m ts2.cli turnover-frontier
python -m ts2.cli regime-diagnostics
python -m ts2.cli neutral-enhance
python -m ts2.cli neutral-overlay-audit
python -m ts2.cli sector-concentration-audit
python -m ts2.cli rebalance-timing-audit
python -m ts2.cli weight-perturbation-audit
python -m ts2.cli ashare-exec-stress
python -m ts2.cli basis-stress-audit
python -m ts2.cli check-config-lock
python -m ts2.cli paper-reconcile

# 3. 赛道 B：多周期微观消融 / 4H 参数高原与多币核心 / 8H 套利压力审计 / 4H+1H 混合执行 / 15m 被动 Maker 回归 / 1H 滚动时序动量对照
python -m ts2.cli intraday-ablate --symbols BTCUSDT ETHUSDT --interval 4h --include-carry --include-trend
python -m ts2.cli intraday-robustness
python -m ts2.cli intraday-carry-stress
python -m ts2.cli intraday-exec-stress
python -m ts2.cli intraday-blend-sensitivity
python -m ts2.cli intraday-mtf-exec
python -m ts2.cli intraday-15m-maker
python -m ts2.cli intraday-ts-momentum
python -m ts2.cli intraday-trade-diagnostics --replica
python -m ts2.cli sync-crypto-universe --max-workers 8
python -m ts2.cli crypto-universe-audit --replica
python -m ts2.cli exec-tca-audit --replica
python -m ts2.cli intraday-preview --symbol BTCUSDT --interval 4h

# 4. 跨赛道税后实盘风险网关 / 收缩协方差网关 / Carino 四因子回撤解剖 / 实验双跑独立审计 / 重建离线研究门户
python -m ts2.cli production-gate
python -m ts2.cli joint-stress-audit
python -m ts2.cli joint-scale-audit
python -m ts2.cli drift-monitor
python -m ts2.cli calendar-report
python -m ts2.cli export-audit-bundle
python -m ts2.cli verify-audit-bundle paper_desk/bundles/<BUNDLE>.zip
python -m ts2.cli portfolio-gate --equities-exp experiments/<EQ_UUID> --intraday-exp experiments/<IN_UUID>
python -m ts2.cli drawdown-anatomy --equities-exp experiments/<EQ_UUID> --intraday-exp experiments/<IN_UUID> --gate-exp experiments/<GATE_UUID>
python -m ts2.cli verify experiments/<RUN1> --replica experiments/<RUN2>
python -m ts2.cli audit-all
python -m ts2.cli status-summary --strict
python -m ts2.cli portal

# 5. 本地离线模拟盘单点调仓、联合盯市、多期连续逐日滚动回放与跨赛道一键联合简报
python -m ts2.cli paper-init paper_desk/ts2_all4_dual_2000w --preset ts2_all4_dual_hedged_ic_im --capital 20000000 --overwrite
python -m ts2.cli paper-plan paper_desk/ts2_all4_dual_2000w --date 2026-08-31 --apply-fills
python -m ts2.cli paper-mark paper_desk/ts2_all4_dual_2000w --date 2026-09-30
python -m ts2.cli paper-roll paper_desk/ts2_2026_walkforward_2000w --start 2026-01-01 --end 2026-09-30 --capital 20000000 --accrue-rf-cash
python -m ts2.cli paper-report paper_desk/ts2_2026_walkforward_2000w
python -m ts2.cli crypto-paper-roll paper_desk/ts2_crypto_16m_100k --capital 100000 --cost-mult 1.0
python -m ts2.cli joint-paper-roll paper_desk/ts2_joint_hrp_2000w --method hrp --capital 20000000 --cost-mult 1.0
python -m ts2.cli crypto-signal-board
python -m ts2.cli briefing --date 2026-09-30
python -m ts2.cli export-dossier
python -m ts2.cli daily-ops --date 2026-09-30
```
