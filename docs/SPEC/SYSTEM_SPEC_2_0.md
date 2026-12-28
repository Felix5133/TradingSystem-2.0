# 交易系统 2.0 系统技术规范（`SYSTEM_SPEC_2_0`）

## 1. 设计目标与硬性边界

1. **只读上游数据契约**：所有上游数据目录（`d:\交易系统\data\ashare`、`d:\交易系统\data\raw`、`d:\交易系统\data\processed`、`d:\交易系统\experiments\65e1e35e1d1b4f3f8f51903af5e89736`）以及三套前代仓库（`d:\交易系统1.0`、`d:\交易系统`、`d:\Self-Evolving_Trader`）均严格只读，加载阶段逐文件校验 SHA256 或官方 `.CHECKSUM`。
2. **离线安全不变量**：`ts2.config.DEPLOYABLE = False`、`ts2.config.HOLDOUT_PROMOTED = False`，不包含任何交易所/券商 API 私钥读取或实盘下单网络请求。
3. **样本诚实性**：2020–2025（A 股主历史样本，72 个月）、2026.01–09（A 股已查看扩展期，9 个月）及 2024.01–2025.04（加密永续已查看研究期）统一标记为已查看研究样本（`Research / Seen Extension`），严禁包装为独立封存集。

## 2. 赛道 A（`ts2.equities`）技术规范

### 2.1 正交因子配方与 VIF 门控（目标 `VIF < 1.5`）

所有因子均在 `(date, band, industry)` 内执行双侧 2.5% 缩尾后的横截面百分位秩映射（金融行业剔除应计现金流项，仅保留 ROE 质量秩）：

- **`ts2_small_def3`（20–50 亿防守 3 因子）**：
  $$S_{\text{small}} = 0.45 f_{\text{ivol}} + 0.25 f_{\text{quality\_clean}} + 0.30 f_{\text{value\_ep}}$$
- **`ts2_ortho_mid`（50–100 亿、100–200 亿中盘正交 5 因子）**：
  - 双核低波融合 $f_{\text{lowvol\_blend}} = \text{Rank}(0.5 f_{\text{ivol}} + 0.5 f_{\text{parkinson}})$；
  - 残差上影线 $f_{\text{upper\_shadow\_ortho}}$：先在 `(date, band)` 内对 $(f_{\text{ivol}}, f_{\text{parkinson}})$ 做带截距 OLS 回归取残差，再于 `(date, band, industry)` 重排分位数；
  $$S_{\text{mid}} = 0.35 f_{\text{lowvol\_blend}} + 0.10 f_{\text{upper\_shadow\_ortho}} + 0.20 f_{\text{quality\_clean}} + 0.20 f_{\text{value\_ep}} + 0.15 f_{\text{roe\_stability}}$$
- **`ts2_ortho_large`（200–500 亿中大盘双估值锚正交 5 因子）**：
  - 为消除 $\text{E/P} = \text{ROE} \times \text{B/P}$ 的三变量对数共线三角，将 $f_{\text{value\_ep}}$ 与 $f_{\text{value\_bp}}$ 先 50/50 融合并在 `(date, band, industry)` 重排为双估值锚 $f_{\text{value\_blend}}$（30% 权重，等价于 15% E/P + 15% B/P）：
  $$S_{\text{large}} = 0.30 f_{\text{lowvol\_blend}} + 0.10 f_{\text{upper\_shadow\_ortho}} + 0.15 f_{\text{quality\_clean}} + 0.30 f_{\text{value\_blend}} + 0.15 f_{\text{roe\_stability}}$$
- **`ts2_biweekly_fast`（10 交易日双周频中盘快变量增强配方）**：
  $$S_{\text{fast}} = 0.25 f_{\text{lowvol\_blend}} + 0.15 f_{\text{quality\_clean}} + 0.10 f_{\text{value\_ep}} + 0.10 f_{\text{roe\_stability}} + 0.25 f_{\text{overnight\_rev}} + 0.15 f_{\text{turn\_cv}}$$

### 2.2 组合构建、新仓跳空过滤与动态 Beta 对冲

- **持仓状态感知的新开仓跳空过滤（`entry_gap_exclude_fraction = 0.20`）**：仅对**尚未持有**的新候选标的剔除各市值带内过去 20 日最大绝对隔夜跳空（`max_gap_20d`）最极端的 20%，已持有老仓位不受干扰，从而在不增加双边换手的前提下规避事件跳空风险。
- **整手执行与摩擦核算**：信号日 `T` 收盘产出目标，执行日 `T+1` 未复权收盘整手成交（科创板 `688*` 为 200 股起步、其余 100 股整手），叠加佣金（1.5 bps，最低 5 元）、过户费（0.1 bps）、三段式历史印花税（10/5 bps）与 $0.1 \sigma \sqrt{Q/\text{ADV}}$ 冲击成本（上限 5%）。
- **动态 OLS Beta 对冲、双指数市值匹配与风格断裂实质降敞口**：
  - 单指数模式（`hedged/sm_im_b6_fracture_guard`）：过去 60 交易日无前视 OLS 估计组合相对中证 1000（`000852`）的滚动 $\hat{\beta}_{60}$；当 $\text{corr}_{60} < 0.65$ 且 $\hat{\beta}_{60} < 0.50$ 时判定为微盘与对冲指数风格脱钩，同时压降空头期货对冲比并将股票多头总敞口实质缩减 25%（计入双边股票调仓摩擦）。
  - 双指数市值匹配模式（`hedged/all4_dual_ic_im`）：将 20–100 亿（含 50–100 亿双周快变量）子腿精确匹配中证 1000（IM，6.0%/年贴水假设），将 100–500 亿（含 100–200 亿双周快变量）子腿精确匹配中证 500（IC，4.5%/年贴水假设），隔离单一市值带基差断裂传染。
  - 下行非对称风控叠层（`overlay/all4_asym_downvol`）：仅在指数跌破滞后 60 日均线且下行半方差超限时收缩总敞口，牛市高波动上行期永不误降仓位。
- **FIFO 差别化股息红利税、离散整手期指（200 元/点）与宽基 ETF 融券对冲现实审计（`ts2.equities.hedging_reality`）**：
  - 逐笔 FIFO 匹配双层 SHA256 校验的 28,649 条真实除权派现记录（`r6_dividend`），严格按财税〔2015〕101 号扣收差别化红利税（持股 $\le 30$ 自然日 20%、$31 \sim 365$ 日 10%、$> 365$ 日免税；除息日当日开盘新买仓位不享当期分红）。
  - `replay_discrete_futures_hedged`：严格基于调仓前一日指数收盘价与中金所 200 元/点乘数将目标空头量化为整数手数，并施加 15% 期货保证金占用不超过预留现金池 90% 的防穿仓硬上限，联合 `.meta` SHA256 校验的 `512100`/`510500` 100 份整手宽基 ETF 融券对冲（含后复权分红补偿与 8.35%/10.35% 融券息）进行跨资金体量对照。
  - `neutral_allocator`（跨市值带残差下行半波动率动态配权与自由现金无风险计息）：对未被 15% 期指保证金占用的自由预留现金按滞后已知完整月 CH-3 `rf_mon` 计息（零额外波动与回撤代价提升 `+17.7 ~ +18.9 bps/年`）；滞后 60 日对冲残差下行半波动率反比配权在 2024 微盘流动性冲击年将最大回撤相对削减 21%（`-6.01% → -4.74%`）。
- **正交现金派息意愿因子消融与主配方防挑选纪律（`ts2.equities.dividend_alpha`）**：
  - 严格基于 `available_date < signal_date` 且 `ex_date` 处于过去 365 日内的已实施现金分红构造 `raw_div_yield_ttm`，并在 `(date, band)` 内对 `(f_value_blend, f_value_ep, f_quality_clean)` 做横截面 OLS 正交化得到 `f_div_payout_ortho`（将原始股息率与估值共线导致的 `VIF = 1.658` 压回 `1.038 ~ 1.040`，全配方最大 `VIF <= 1.459 < 1.5`）；实证表明其在 `100-200` 亿中盘档具备税后年化 `+101 bps` 增量与免税长持降换手优势，但在 `50-100`/`200-500` 亿及 2026 扩展期不占优，故严守防后验挑选原则，保持四档主旗舰配方不变。
- **二梯队储备因子扩展、横截面 RankIC HAC 审计与 T+1 日内 5m 拆单滑点审计（`ts2.equities.factor_expansion`、`ts2.equities.intraday_exec_audit`）**：
  - 三项严格时点因果储备因子（`f_no_dilution_ortho` 12 个月净回购缩股率、`f_vwap_dev_ortho` 20 日未复权 VWAP 成本支撑偏离含因果量纲自动校准、`f_abn_turn_ortho` 20d/60d 异常换手降温）经横截面 OLS 正交化后自身 `VIF ∈ [1.009, 1.065]`，三套增强配方全员满足 `VIF <= 1.493 < 1.5`；单因子残差 RankIC 在 2020–2025 均显著为正（`f_no_dilution_ortho` 月频 `HAC t = +3.70`；`f_vwap_dev_ortho` 与 `f_abn_turn_ortho` 双周频 `HAC t = +3.37 / +2.96`），双周频 `ts2_biweekly_fast_v27` 在 2023–2026 呈现税后正增量，但全样本（2020–2025）Top-30 持仓不优于原一梯队主配方，坚守防挑优准则保持默认 `TS2_RECIPES` 与 `BAND_FLAGSHIP_SCORE` 不变；
  - `intraday_exec_audit` 基于只读 `r5_bars`（469 份 2026 月初 T+1 执行日 5 分钟未复权 K 线，组合 SHA256 锁定），在 5% 单棒成交量上限与未成交结转约束下对比 `open_benchmark`、`twap_first_30m`、`vwap_full_day` 与 `twap_last_30m`，揭示月初调仓日内显著正漂移特征（买单宜开盘/早盘执行，卖单采用早盘 30m TWAP 或全日 VWAP 平均较开盘价增厚 `+6.18 bps` / `+12.89 bps`）。
- **跨财报源与跨行业体系 2×2 税后结构稳健性审计（`ts2.equities.structural_invariance`）**：
  - 在 `2021-11-30..2026-08-31` 月末信号共同覆盖窗上，分别替换季报数据源（派生 `quarter.parquet` vs `r3_filings/filings.parquet` 直接现金流量表 `cash`/股东权益 `book`，严格保持一致的法定披露底线 `floor` 与 YTD→TTM 因果 formula）与行业分类体系（申万 20 组 vs 官方证监会 `r3_sector` 18 个均衡组，`J**` 统一映射为 `"金融"` 触发金融应计项豁免），全部 4 套变体 `VIF <= 1.483 < 1.5`，税后纯多头日收益相关性高达 `0.991–0.998`、夏普留存率 `95.8%–97.2%`，全部 8 条路径通过 `2021-12..2025-12` BY-FDR 校正（`q <= 0.044`）。
- **A 股 ST 风险警示三源盲区与极端退市核销压力审计（`ts2.equities.st_delist_audit`）**：
  - 只读 SHA256 校验接入 `gap_hf/st.zip.range`（1,241 条 Qlib ST 区间）与 `st/manifest.json`（206 份 Baostock 个股日线 CSV），交叉核验主面板漏标盲区（共 28 只 / 28 股-日）并验证 `union_st_hard_filter` 与年度最差持仓 `-50% / -80% / -100%` 核销冲击下的净值弹性。
- **A 股月边界独立行情交叉对账与组合复核审计（`ts2.equities.quote_reconcile`）**：
  - 只读 SHA256 校验接入 `boundary/`（192 期全市场月首/月末未复权 OHLCV，`amount` 自动万元→元换算）与 `gap/`（315 份复权补缺 JSON）；在 2020–2025 全部 144 个月边界（676,652 股-日）验证收盘 `1bp` 精确一致率 `100.00%`、开盘 `99.93%`，替换后组合夏普留存率 `100.00%`（日相关 `1.000000`）。
- **A 股多持有期因子衰减与逐自然年 RankIC 审计（`ts2.equities.factor_decay`）**：
  - 在 `1m / 2m / 3m / 6m` 四个前瞻持有期上以重叠阶数校正 `HAC t`（`lags = max(h, 3)`）检验一梯队 12 项单因子与主总分半衰期，量化慢变量低换手优势及 2026 扩展期分化。
- **A 股税后换手-成本帕累托前沿审计（`ts2.equities.turnover_frontier`）**：
  - 在统一 FIFO 红利税与 `1x / 2x / 3x` 摩擦下验证 9 组 `target_n ∈ {20, 30, 50}` × 留仓迟滞配置，确证默认 `n30_ts2_hyst` 在 `all4_long`（3x 留存 `94.6%`，税率 `7.49%`）与 `neutral_dual_20m`（2x 留存 `97.9%`）双双帕累托占优。

## 3. 赛道 B（`ts2.intraday`）技术规范

1. **高周期严格因果对齐与完备桶重采样**：任意决策时刻 `t`（由基础周期 `close_time` 定义）仅可见 `high_bar.close_time <= t` 的已完全收盘高周期 K 线；当请求 `2h / 4h / 1d` 且原生月度归档缺省时，`resample_bars_causally` 仅聚合满额完备的 `1h` K 线桶（`open/high/low/close/volume/taker_buy_volume/trade_count/funding` 与原生归档逐字段误差 `< 1e-9`）。
2. **零前视冻结价值区（Frozen VP）**：判定区间边缘接受/拒绝突破时，对比基准严格锁定 `bars[:-2]` 先验窗口的 `frozen_vah / frozen_val`（4H 波段自动扩展至多日 54 根 K 线分布），彻底杜绝突破 K 线自身成交量污染价值区边界。
3. **同源订单流单票聚合（Single-Vote Aggregator）**：将成交笔数归一化主动买卖失衡（Trade-Flow Imbalance）、被动吸收（Passive Absorption）、盘口 OFI 与持续驻留大墙合并为单一有界得分 `flow_vote ∈ [-1, +1]`，避免多重共线指标重复计票。
4. **盈亏比、Maker/Taker 费率区分、4H 趋势跟踪与 8H 资金费率套利三机制**：
   - `RR1 ∈ [1.0, 1.5]` **仅微调止损 SL**（严禁人为下压结构目标位 TP1，且调整后 SL 不得跨越入场价）；触及 `TP1` 平半仓（50%）并**保持原始结构止损位不变**，剩余半仓博取 `TP2`；
   - 被动驻留限价单（Resting Limit 入场及 `TP1/TP2/Frozen POC` 限价止盈）按被动 Maker 费率（`1x = 2.0 bps/边`）结算，主动突破单（Stop 入场）、止损出场与超时市价平仓按全额 Taker 费率+点差+滑点（`1x = 7.5 bps/边`，`2x = 15.0 bps/边`）结算；其中 `simulate_15m_va_maker_reversal`（`ts2.intraday.maker_reversal`）针对 15m 震荡区间（冻结价值区宽度 `>= 2.2 ATR` + 边缘拒绝 + 订单流衰竭门控）采用双边被动 Maker 限价入场与冻结 POC 止盈（同棒 SL/TP 冲突严格优先判止损），将 15m 总摩擦削减约 60% 并在 `ETHUSDT` 15m 上实现净收益转正（夏普 `1.845`）；
   - `simulate_4h_trend_micro` 与 `simulate_4h_signal_1h_micro_exec`（`ts2.intraday.mtf_exec`）：无固定止盈封顶的 4H 唐奇安 20 棒突破 + 3.2 ATR 吊灯棘轮移动止损引擎，支持零前视微观结构门控（经 12 组二维参数邻域验证为 1x/2x 全网格 100% 盈利高原）；并支持下沉至原生 `1H` K 线执行 `0.20 ATR` 被动回踩限价单（Maker `2.0 bps`）+ `1H` 单票主动订单流（`|flow_vote| >= 0.22`）防踏空追入混合撮合（实证节约 `27.4%–27.9%` 总摩擦，在 `ETHUSDT` 2x 恶劣摩擦下实现净收益与回撤双改善，而单边奔逸型 `BTCUSDT` 适用直接 4H Taker 执行以规避回踩逆向选择）；
   - `simulate_funding_carry` 与 `blend_cross_symbol_vol_adaptive`：基于已结算 8h 资金费率 9/21 次结算快慢均值迟滞状态机，`i` 棒收盘出信号、`i+1` 棒建平仓（严格满足 `signal_time < entry_time`），双边扣除现货+永续双腿摩擦（1x = 15 bps/次，2x = 30 bps/次）；并支持基于滞后 15 日实现波动率与已结算费率水位的 BTC+ETH 因果反波动率趋势套利自适应核心组合（`MULTI/4h/vol_adaptive_core`）；`simulate_funding_carry_stressed`（`ts2.intraday.carry_stress`）补充 36 组二维迟滞×冷却期高原网格及基差滑点（15/30 bps）、3x 负费率冲击与 50bps ADL 强减联合黑天鹅压力审计。
   - `simulate_1h_rolling_ts_momentum`（`ts2.intraday.ts_momentum`）：1H 过去 60 日（1440 棒）严格因果滚动经验分位数多尺度动量（12h/48h）与波动率突破（24h）引擎；16 个月实证表明 1H 高换手（165–300 笔）在真实 Taker 摩擦与震荡均值回归下无法产生稳健净超额（全族 `CSCV PBO = 0.600`），作为证伪对照正式留档，反向确证赛道 B 坚持低频 4H 唐奇安微观门控趋势的必要性。

## 4. 跨赛道风控网关（`ts2.risk`）、模拟盘联合盯市与全局自检（`ts2.cli doctor`）

- **周末复利无损跨资产对齐与收缩协方差配置**：24/7 加密日收益将周末及节假日净值复利归并至紧邻下一交易日并截取真实共同样本窗（消除零填充对协方差的低估失真）；样本协方差统一施加 $\Sigma_{\text{shrunk}} = (1-\delta)\Sigma + \delta \cdot \text{diag}(\Sigma)$（默认 $\delta = 0.05$），支持 `equal`、`inverse_vol`、`risk_parity`、`hrp`、`mean_variance`、`kelly` 六种配置器。
- **硬风控网关（`RiskGuard`）**：统一拦截单子策略权重上限（35%）、总杠杆上限（1.0x）、目标年化波动率缩放（12%）与组合回撤阶梯熔断（回撤达 75% 阈值减半仓、达 100% 阈值清仓保护）。
- **模拟盘时点因果期指手数核算、联合盯市（`paper-mark`）、跨期连续滚动回放（`paper-roll`）、跨赛道联合简报（`briefing`）与一键全局自检**：`paper-plan` 基于信号日及以前 60 交易日目标篮子复权收益序列，因果估计相对 `000852`（IM，200 元/点）与 `000905`（IC，200 元/点）的滚动相关系数、实测 Beta、断裂预警与目标整手空头并在 `--apply-fills` 时登记空头合约；`paper-mark` 与 `paper-roll`（`ts2.desk.walkforward`，含期指换月损益结转现金守恒与退池旧持仓当日市价平仓对齐）支持单日及任意多月区间的逐日股票多头 + 期指整手空头联合盯市对账；`briefing` 一键聚合双赛道因果状态与跨赛道 `HRP` 安全权重，生成零外链 Markdown 与 JSON 简报；实验看板（`dashboard.html`）内联渲染净值与水下回撤双 SVG 图表；`ts2.cli doctor` 一键只读核验离线安全常量、全部上游归档、全部封印实验目录与模拟盘账本状态。
- **多重假设检验、Carino 四因子回撤解剖与不可变双跑核验（`verify --replica`）**：全实验自动输出 Newey-West HAC $p$ 值、任意相关 Benjamini-Yekutieli FDR $q$ 值、移动分块自助法 95% 置信区间、PSR/DSR 及 CSCV PBO 过拟合概率（`multiple_testing_audit.csv`）；`ts2.audit.drawdown_anatomy` 采用 Carino (1999) 对数平滑多期归因将各策略 Top-5 水下回撤精确无残差拆解为市场 Beta、正交风格基差、特质 Alpha 与显式摩擦四分量，并评估四大历史危机压力矩阵；研究门户（`experiments/portal.html`）按非 HTML 产物 SHA256 指纹自动折叠配对主实验与 `--replica` 实验并置顶三大支柱旗舰记分卡。
- **跨赛道税后实盘风险网关与 2,000 次环形区块自助尾部风险表面（`ts2.risk.production_gate`）**：将 2000 万税后离散整手 `IC+IM` 现金增强双袖套、非对称下行风控叠层与周末复利无损对齐的 `MULTI/4h/vol_adaptive_core` 等 4 条加密袖套联立，在 1x 与 2x 联合摩擦下对比 6 种 5% 对角收缩协方差配置器与 2 套固定机构风险预算核心（`inst_market_neutral_core` / `inst_balanced_all_weather`）；通过保留波动聚集性的 10 日块长环形区块自助法（2,000 条模拟年路径）输出 VaR/CVaR（95%/99%）、Ulcer Index、Omega Ratio 与年度亏损/回撤越界概率（全族 `CSCV PBO = 0.050`）。
- **A 股因果宏观/风格状态机与 2026 风格脱钩归因（`ts2.equities.regime_diagnostics`）**：严格采用滞后 1 日指数指标划分趋势（`bull/sideways/bear`）、大小盘风格（`small_tailwind/style_balanced/large_tailwind`）与波动率状态（`high_vol/low_vol`），冻结 2020–2025 主样本 CH-3 暴露以加法恒等式拆解 `2026.01–09` 残差 Alpha 与风格贡献，并量化核心因子在各象限下的条件 `1m` RankIC。
- **跨赛道相关性归 1 与同步尾部压力审计（`ts2.risk.joint_stress`）**：零随机数确定性构造 `baseline_empirical` / `corr_shock_05` / `corr_shock_08` / `tail_sync_crisis` / `vol_spike_2x_corr_07` 五档极端情景，对照裸组合与 `RiskGuard` 硬风控网关的回撤、99% 日 CVaR 与极端单日亏损削减幅度（`vol_spike_2x_corr_07` 下 `hrp` 回撤削减 `+270 bps`、CVaR 削减 `40.2%`）。
- **A 股中性线因果风控叠层消融（`ts2.equities.neutral_risk_overlay`）**：在两条税后离散整手中性线上以 15 bps 单边切换摩擦与滞后 CH-3 现金计息实证对比 6 套 `t-1` 滞后风控叠层（`corr_fracture_throttle` 全样本夏普留存 `99.5%`、回撤削减 `+623 bps`；`composite_causal_guard` 2026.01–09 回撤削减 `+903 bps`；高频均线切换 `ewma_neg_momentum_guard` 淘汰）。
- **赛道 B 多周期只读微结构信号看板（`ts2.desk.crypto_board`）**：加权融合 `15m/1h/4h` 订单流单票、Al Brooks 周期、冻结价值区与 8H 费率状态，产出零外链暗色 HTML 看盘看板（`paper_desk/crypto_board/latest_board.html`）并直链门户。
- **A 股逐行业剔除 (LOSO) 与集中度审计（`ts2.equities.sector_concentration_audit`）**：量化有效独立持股数（`108.8`）、`HHI`（`0.0092`）、剔除 Top-5 牛股收益留存率（`92.0%`）及 Top-8 申万行业逐一剔除后 `all4_long`（夏普留存 `90.8%–97.6%`）与 `neutral_dual_20m`（夏普留存 `79.0%–94.7%`）的跨行业广谱稳健性。
- **机构级一页式尽调白皮书生成器（`ts2.audit.dossier`）**：一键聚合全部 SHA256 校验实验结论、离线模拟盘账本、`doctor` 体检状态与强制风险披露，输出 JSON/MD 与零外链暗色 HTML 白皮书（`paper_desk/dossier/ts2_executive_dossier.html`）。
- **赛道 B 4H 执行退化与插针滑点压力审计（`ts2.intraday.exec_stress`）**：在向后兼容扩展 `extra_stop_slip_bps` 与 `entry_delay_bars` 的基础上，确定性压测 8 档极端执行退化情景（`MULTI` 8/8 全正，`combined_exec_swan` 下仍录得 `+6.14%`、夏普 `1.112`、留存 `63.5%`）。
- **A 股月内四相位调仓运气与延迟衰减审计（`ts2.equities.rebalance_timing_audit`）**：验证月末/D5/D10/D15 四相位与四路错峰合成（`all4_long` 夏普留存 `94.2%–99.5%`，`neutral_dual_20m` `87.8%–101.7%`）及 `T+1..T+5` 延迟衰减（`all4_long` `T+5` 仍留存 `95.1%`）。
- **一键只读日终运营流水线（`ts2.desk.ops_pipeline`）**：按 `doctor → briefing → crypto-signal-board → export-dossier → portal` 顺序确定性编排（异常即熔断，复用体检报告，实测 12.09s 全绿）。
- **A 股 LOFO 与权重扰动稳健性审计（`ts2.equities.weight_perturbation_audit`）**：17 组确定性变体证实零参数纯等权夏普留存 `94.9%`（`all4_long`）、10 组 ±20% 扰动夏普留存 `95.5%–101.4%`（`neutral_dual_20m` `91.5%–107.7%`），无尖峰权重过拟合。
- **全量不可变实验深度审计（`ts2.audit.ledger_audit`）**：独立核验全部 76 批封印实验与 37 组配对双跑（`76/76`、`37/37` 逐字节一致，`failed_experiments: 0`）。
- **赛道 B 跨币混合层 48 组参数高原审计（`ts2.intraday.blend_sensitivity`）**：对 `MULTI/4h/vol_adaptive_core` 开展 `vol_lookback_bars × rebalance_every_bars × carry_ann_threshold`（48 组）及 3 组静态零参数对照审计（1x/2x 摩擦均 `48/48` 全正，`CSCV PBO = 0.450`，诚实披露静态等权对比与维持固定基准纪律）。
- **未来封存集（Sealed Holdout）只读数据准入与防重叠校验器（`ts2.data.ingest_contract`）**：固化已查看研究边界（A 股 `<= 2026-09-30`、加密 `<= 2025-04`），提供 SHA256/`.CHECKSUM`、OHLCV 合法性、时间单调递增与零重叠准入校验（CLI `check-ingest-readiness`，违规返回退出码 `1`）。
- **跨赛道 5 档资金规模联合可执行性与起投门槛审计（`ts2.risk.joint_scale_audit`）**：在 `2M–50M CNY` 五档规模上对比 `dual_futures_ic_im` 与 `etf_short_512100_510500` 及按规模插值的加密核心（`2M` 宜 ETF 融券，`10M` 达期指推荐门槛 RMSE `0.094`，`20M` 夏普 `2.434`，`50M` 1.5x 滑点夏普 `2.307`）。
- **四大旗舰月度收益热力日历与水下恢复诊断（`ts2.audit.calendar_report`）**：输出自然年×12 月复利收益日历及最长/平均/当前水下交易日数（`prod_gate/hrp/cost_1x` 最长水下 `37` 日、平均恢复 `8.0` 日）。
- **跨赛道滚动策略漂移与下行 CUSUM 衰减监测（`ts2.risk.drift_monitor`）**：严格零前视扩张残差 CUSUM 精准命中 `2024-02-05` 与 `2026-06-30` 历史冲击，期末全员恢复 `NORMAL`；跨赛道 60d 滚动相关全期 `0` 天越界 `|ρ| >= 0.40`。
- **机构级自包含离线合规证据包与验包器（`ts2.audit.bundle_export`）**：输出带 `BUNDLE_MANIFEST.json` 全量 SHA256 与全实验索引的 `.zip` 证据包，提供内存级独立验包（篡改/夹带/安全违规返回退出码 `1`）。
- **A 股跨市值带风险贡献、LOBO 与双腿对冲归因审计（`ts2.equities.band_attribution_audit`）**：量化四市值带 Euler 风险贡献（`effective_n_risk = 3.961`）、分散化比率（`1.052`）、崩盘日尾部相关性跳升（`0.818 → 0.928`）、逐带剔除最低夏普留存（`87.0%`）及 IM/IC 双腿超额（`sm_leg` IR `1.218` / `ml_leg` IR `0.514`）。
- **赛道 B 逐笔交易级分布、去极值留存与蒙特卡洛顺序重排压测（`ts2.intraday.trade_diagnostics`）**：审计 8 条单币核心路径与双币合池流（105 笔，`PF = 1.364`，`+11.88R`，100% 因果一致），揭示趋势右偏特征（去 Top-1 留存 `68.1%`、去 Top-3 留存 `11.5%`）、分币种门控分化及 2,000 次洗牌 P95 回撤 `-6.27%`（`<-15%` 概率 `0.0%`）。
- **跨赛道再平衡频率/漂移带与资金划转延迟压力审计（`ts2.risk.rebalance_friction_audit`）**：在 `hrp` 与 `inverse_vol` 上压测 10 组再平衡与跨通道摩擦情景（`delay_3d_cost_25bps` 下夏普留存 `89.0% / 93.4%`，`drift_band_5pct` 将 `inverse_vol` 划转减少 31 次并提升夏普至 `2.016`）。
- **全系统一键只读健康总览仪表板（`ts2.audit.status_summary`）**：纯只读聚合安全红线、实时配置锁、全量实验审计、日终流水线、模拟盘对账、封存集准入与合规证据包 7 项检查，支持 `--strict` 门禁退出码。
- **A 股一梯队正交因子跨期 VIF 漂移与相关稳定性审计（`ts2.equities.factor_correlation_stability`）**：逐月×市值带审计 81 期主配方 VIF（揭示 2026 防御因子共线性上漂，`f_roe_stability` vs `f_value_ep` `+0.149`，最低覆盖率 `95.03%`）。
- **赛道 B 24/7 UTC 4H 时段/星期效应与开仓会话质量归因（`ts2.intraday.funding_seasonality_audit`）**：确认 `MULTI` 周末贡献 `17.5%` 收益、套利周末占比 `25.4%–26.1%`，且亚/欧/美三大开仓会话全部正盈利（PF `1.259 / 1.578 / 1.308`）。
- **TS 3.0 阶段 1 — Binance 增量封存归档同步器（`ts2.data.binance_sync`）**：拒绝 `<= 2025-04` 与上游目录误写，隔离落盘 `data_staging/crypto_holdout/`，逐文件校验 `.CHECKSUM` SHA256 并联动 `check-ingest-readiness`。
- **TS 3.0 阶段 1 — 一次性 Sealed Holdout 评估网关（`ts2.audit.holdout_eval`）**：强校验配置锁零漂移、`READY_FOR_SEALED_HOLDOUT` 准入与不可变单次消耗账本，严防封存集反复调参。
- **TS 3.0 阶段 1 — 追加式哈希链前向影子盘（`ts2.desk.shadow_book`）**：以 `shadow_chain.jsonl` SHA256 哈希链、日期单调性与配置锁指纹锁定真实前向业绩，篡改即报警。
- **A 股 7 档极端流动性/滑点/涨跌停收紧执行压力审计（`ts2.equities.execution_stress_audit`）**：7/7 情景全通过 `audit_holdings` 守恒核验，`combined_ashare_exec_swan` 下 `all4_long` 与 `neutral_dual_20m` 夏普留存分别达 **`91.9%` / `85.8%`**。
- **模拟盘 vs 封印研究逐日跟踪误差对账器（`ts2.desk.paper_reconcile`）**：`ts2_crypto_16m_100k` 与 `ts2_joint_hrp_2000w` 均达成 **`EXACT_MATCH`**（`0.00 bps`），`ts2_2026_walkforward_2000w_rf` 日相关 `0.9761`（`WITHIN_TOLERANCE`）。
- **期指贴水盈亏平衡与保证金率压力审计（`ts2.equities.basis_stress_audit`）**：盈亏平衡平均贴水 `> 13.5%`，相对 `8.35%` 双 ETF 融券切换临界贴水为 **`9.80%`**；`20%` 保证金零截断、`25%` 仅 `14` 次截断。
- **核心策略参数与安全红线防漂移锁（`ts2.audit.config_lock`）**：规范化 SHA256 快照监控全部不可变配方、摩擦与风控常数，漂移即阻断（退出码 `1`）。
- **加密 Sealed Holdout 归档准入与首次实证（TS 3.0 方向 1）**：`ts2.data.ingest_contract` 同时校验 Binance Vision `1h` K 线与 `fundingRate`（`calc_time` / `last_funding_rate`）归档，阻断无 K 线与重叠月份；首次真实封存集 `crypto:2025-05..2026-11`（76 份 `.CHECKSUM` 核验归档，主实验 `0d107459b4c249369a96e169e34f8eef` / replica `94683038f0534ab1bb877fdcea1e3b66`）裁决 **`HOLDOUT_DEGRADED`**（`MULTI 1x` `+6.62%` / Sharpe `0.732` / MaxDD `-6.35%`，`2x` Sharpe `0.458`；套利双腿 1x/2x 全正收益低回撤，BTC 趋势腿显著收敛）。该窗口已记录入 `holdout_consumption_ledger.json`，严禁回头调参。
- **TS 3.0 阶段 2 — 赛道 A 第二正交 Alpha 支柱证伪审计（`ts2.equities.pillar2_alpha`）**：在不触碰配置锁的前提下，构建顺序 OLS 正交化（`VIF <= 1.442 < 1.5`）的残差动量 / ROE&CFO 加速度 / 资金流高点逼近度支柱并双跑验证（`d68d928c98fb43ce8f6c97a781c76b19` / `7c70fc63abe048fca9b804ce189866bc`）；实证确认横截面近零相关（`-0.027`），但正向动量与资金流在 A 股显著反转（`f_resid_mom_raw t=-4.75`、`f_moneyflow_str_ortho t=-3.01`），**结论为不予晋升**，保留为负向证伪档案。
- **TS 3.0 阶段 3 — 赛道 B Top 10 多币截面扩展（`ts2.intraday.cross_section`）**：并发安全同步 10 币 × 35 月（`700 / 700` 份官方 `.CHECKSUM` 核验归档、零缺失）并双跑验证（`19b89468e00340d3b5b498f54f5c4cf0` / `66eb070aa52042588c5e5e4afacb25d6`）；`UNIVERSE_10/vol_adaptive_core` 在全三窗全面击败双币基线（35m 1x 夏普 **`1.260` vs `1.094`**、MaxDD **`-5.85%` vs `-6.35%`**；扩展期 1x **`0.910` vs `0.734`**；趋势有效赌注数 **`9.58 / 10`**、LOCO 最低留存 **`84.1%`**、家族 `PBO = 0.0`），同时诚实披露低费率期 2x 摩擦下套利腿转负。
- **TS 3.0 阶段 4 — 离线 OMS/EMS 执行层解耦与 TCA 滑点闭环（`ts2.execution`）**：构建严格离线安全锁（拒绝任何非 `IS_OFFLINE_SIMULATOR=True` 适配器）、前置风控网关、追加式哈希链审计与 Perold IS 四维归因；4,468 单双跑闭环（`af50e638882d4994a9b0bcb1f1a399fd` / `c1d3ef089f5042c6817cc67603974357`）确认全部 7 条链 `valid: true`，A 股 `OPEN` 买单 IS **`6.02 bps`**，10 币 `POST_ONLY_MAKER_5BP` 成交率 **`97.86%`** 且混合 Maker 将低费率期 `2x` 套利由 **`-0.84%` 翻正至 `+1.99%`**。
- **TS 3.0 独立假说检验 — A 股“残差反转 + 资金流降温”（`ts2.equities.reversal_cooling_audit`）**：双跑验证（`bc7941bff97149cc9657efdea7b9ef40` / `b8416578979942788bea53323185ab17`，`max_vif = 1.443 < 1.5`），整体组合因 `13.47x` 高换手裁决 **`REJECTED_FRICTION_OR_NO_INCREMENT`**（`neutral/rev_cool_pure_1x` Sharpe `-0.259`）；但原子拆解彻底证伪 `f_resid_rev_ortho`（6m `t=-2.08`）并分离出跨 `2020–2026` 7 年全正、3m `hac_t=+4.75` 的唯一独立候选原子 **`f_cmf_cool_ortho`**（待未来 Sealed Holdout 单独检验）。
- **TS 3.0 阶段 5（v3.4 · 方向 5）— 非结构化公告/事件风险雷达接入 `RiskGuard` 与离线 OMS（`ts2.risk.event_radar` / `event_radar_audit`）**：双跑验证（`0ffb44eb41f94b5a98a5f33d977186a1` / `42a0f63cbbb74285a4713ef484546224`），严格 `strict_before=True` 零前视处理 `26,332` 条真实历史事件（A 股 `26,300` 条、加密 `32` 条），`causality_verified: true`、`radar_hash_chain_valid: true`、`oms_gate_all_passed: true`（7/7 拦 `BUY` 放 `SELL`）、`oms_audit_chain_valid: true`；实证裁决 **`EVENT_RADAR_NEUTRAL_OR_MIXED`**（既有 A 股防御底仓 0 次触碰拉黑；全池高危标的暴跌率高出 `+1.42%~+3.46%` 但均值呈超跌反弹；跨赛道常驻压仓 615 天削减 CVaR99 `+2.80%~+3.72%` 却将 `hrp 1x` Sharpe 由 `0.668` 压至 `0.116`，故仅作单股硬黑名单/OMS 前置风控护栏，不默认常驻自动压仓）。
