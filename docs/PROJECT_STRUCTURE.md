# 交易系统 2.0（`ts2`）工程结构与深模块导航

本目录（`d:\交易系统2.0`）实现双赛道统一的深模块量化研究、回测审计与本地离线模拟盘系统 `ts2`，严格以只读方式消费上游 SHA256 校验归档数据，零外部网络依赖、零实盘私钥、全实验批次不可变登记。

## 1. 顶层目录布局

```text
d:\交易系统2.0\
├── AGENTS.md                         # 仓库离线安全边界、只读上游与不可变实验工作规则
├── pyproject.toml                    # Python >= 3.10 包声明、pytest 配置与 ts2 CLI 入口
├── ts2/                              # 核心深模块源码包
│   ├── __init__.py
│   ├── config.py                     # 只读上游路径契约、交易摩擦常数与安全不变量 (deployable=False)
│   ├── cli.py                        # 统一命令行入口 (equities-study / intraday-ablate / portfolio-gate / verify / paper-* / portal)
│   ├── data/                         # 共享深模块 1：时点因果只读数据底座 (CausalStore)
│   │   ├── ashare.py                 # A 股行情/完整 OHLCV/财报/股本/申万 PIT 行业/指数/CH-3 SHA256 只读加载
│   │   ├── intraday.py               # Binance USD-M 多周期 K 线 (含 taker_buy_volume/count) 与 8h 资金费率 SHA256 只读加载
│   │   └── store.py                  # CausalStore 严格因果切片接口（杜绝日内未收盘高周期 K 线与盘前财报前视）
│   ├── equities/                     # 赛道 A：A 股异构正交多因子 2.0 + 新仓跳空过滤 + 双指数对冲 + 容量压测
│   │   ├── ortho.py                  # 横截面 OLS 残差正交化与分位数重排 + 逐期样本加权 VIF 审计器
│   │   ├── factors.py                # 四套正交配方 (ts2_small_def3 / ts2_ortho_mid / ts2_ortho_large / ts2_biweekly_fast)
│   │   ├── portfolio.py              # 申万行业中性配额、持仓缓冲/加分、仅新开仓隔夜跳空剔除 (entry_gap) 与反波动率加权
│   │   ├── execution.py              # 未复权整手撮合、分红送转股本调整、T+1 涨跌停/停牌顺延、三段印花税 + 1% ADV 容量排队
│   │   ├── hedge.py                  # 60 日滚动 OLS 动态 Beta 单/双指数 (IC+IM) 对冲、断裂实质降敞口与下行非对称风控叠层
│   │   ├── study.py                  # 2020–2026.09 全样本 16 策略研究、CH-3 HAC 归因与 PBO/BY-FDR 多重检验审计
│   │   └── capacity.py               # 单档 100万–2500万 / 全四档 400万–1亿元真实整手与 1% ADV 排队容量压力测试
│   ├── intraday/                     # 赛道 B：多品种日内/波段价格行为 + 微观结构单票聚合 + 4H 趋势与 8H 套利消融台
│   │   ├── microstructure.py         # Al Brooks 5 周期/3 ATR 门控、零前视 Frozen VP、三层 CVD 背离、吸收/OFI/防撤单热力墙、期权 IV/RR25
│   │   ├── aggregator.py             # 同源订单流单票聚合器 (Single-Vote Flow Aggregator，消除多指标重复计票)
│   │   ├── carry.py                  # 严格因果双腿真实摩擦 8h 资金费率套利引擎 (Spot Long + Perp Short 迟滞状态机)
│   │   ├── trend.py                  # 无止盈封顶 4H 唐奇安趋势 + 吊灯移动止损 + 零前视微观结构门控引擎
│   │   ├── engine.py                 # 因果 K 线撮合引擎 (被动 Maker 2bps vs 主动 Taker 7.5bps、RR1 仅调 SL、TP1 平半仓锁原位止损)
│   │   ├── deciders.py               # 参数化规则决策器与跨变体共享因果特征缓存
│   │   └── ablation.py               # 1x / 2x 摩擦下多周期 (15m/1h/4h) 特征栈、4H 趋势与套利组合定量消融 + PBO/BY-FDR 审计
│   ├── risk/                         # 共享深模块 2：收缩协方差跨策略资金配置与组合硬风控网关
│   │   ├── allocator.py              # 5% 对角收缩协方差 + 6 种配置器 (equal / inverse_vol / risk_parity / hrp / mean_variance / kelly)
│   │   └── guard.py                  # RiskGuard 硬风控网关（单子策略上限、总杠杆上限、滚动波动率目标与组合回撤熔断）
│   ├── audit/                        # 共享深模块 3：不可变实验登记、独立复现核验与多重检验统计
│   │   ├── registry.py               # ExperimentRun 上下文（先写 protocol.json，结束封印 complete.json / 异常保留 failed.json）
│   │   ├── verify.py                 # 独立 SHA256 清单核验、净值恒等式抽检与 --replica 双跑逐字节一致性核验
│   │   └── stats.py                  # Newey-West HAC t 检验、Benjamini-Yekutieli FDR、CSCV PBO 过拟合概率与 CH-3 归因
│   └── desk/                         # 共享深模块 4：本地离线模拟盘账本与零外链暗色 HTML 门户
│       ├── paper.py                  # A 股先卖后买整手调仓单生成、1% ADV 容量预警、JSONL 审计台账与日内因果信号预览卡
│       └── portal.py                 # 内联 SVG 净值曲线实验看板 (dashboard.html) 与统一研究门户 (experiments/portal.html)
├── tests/                            # 20 项覆盖阶段 1–5 深模块外部契约的自动化回归测试
│   ├── test_phase1_data_and_audit.py
│   ├── test_phase2_equities.py
│   ├── test_phase3_intraday.py
│   ├── test_phase4_risk.py
│   └── test_phase5_desk_and_cli.py
├── docs/                             # 因子蓝图、架构文档、技术规范与阶段审计日志
│   ├── EFFECTIVE_FACTORS_AND_INDICATORS.md
│   ├── ARCHITECTURE_2_0.md
│   ├── RESEARCH_PROTOCOL_2_0.md
│   ├── PROJECT_STRUCTURE.md
│   ├── SPEC/
│   │   └── SYSTEM_SPEC_2_0.md
│   └── LOGS/
│       └── 2026-12-24.md
├── experiments/                      # 不可变正式实验产出目录 (<UUID>/ + portal.html)
└── paper_desk/                       # 本地离线模拟盘账本与月度整手调仓清单 (CSV + Markdown + JSONL)
```

## 2. 常用命令速查

```powershell
# 1. 运行全量 20 项单元与集成测试
python -m pytest -v

# 2. 运行赛道 A（A 股异构正交多因子 2.0 + 双周频快变量 + 新仓跳空过滤 + 动态 IM 对冲）
python -m ts2.cli equities-study

# 3. 运行赛道 B（BTCUSDT + ETHUSDT 16 个月 4H/1D 微观结构、无封顶 4H 趋势与 8H 套利 1x/2x 摩擦定量消融）
python -m ts2.cli intraday-ablate --symbols BTCUSDT ETHUSDT --interval 4h --include-carry --include-trend

# 4. 运行 A 股百万至亿元级真实整手与 1% ADV 排队容量压力测试
python -m ts2.cli capacity-stress

# 5. 运行跨赛道收缩协方差配置与硬风控网关对比
python -m ts2.cli portfolio-gate --equities-exp experiments/<EQ_UUID> --intraday-exp experiments/<IN_UUID>

# 6. 独立审计实验批次及一键全局健康与防篡改自检
python -m ts2.cli verify experiments/<RUN1> --replica experiments/<RUN2>
python -m ts2.cli doctor

# 6. 初始化与跨期演练本地离线模拟盘
python -m ts2.cli paper-init paper_desk/ts2_sm_im --preset ts2_sm_hedged_im --capital 1000000 --overwrite
python -m ts2.cli paper-plan paper_desk/ts2_sm_im --date 2026-07-31 --apply-fills
python -m ts2.cli paper-plan paper_desk/ts2_sm_im --date 2026-08-31 --apply-fills

# 7. 查看日内因果微观结构诊断卡与重建离线总门户
python -m ts2.cli intraday-preview --symbol BTCUSDT --interval 15m --months 2025-01
python -m ts2.cli portal
```
