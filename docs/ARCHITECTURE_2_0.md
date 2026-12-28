# 交易系统 2.0 架构与演进方案（双线统一深模块设计）

> **设计基石**
> - **继承实证精华**：全面吸收 [EFFECTIVE_FACTORS_AND_INDICATORS.md](file:///d:/交易系统2.0/docs/EFFECTIVE_FACTORS_AND_INDICATORS.md) 中经 `交易系统`（24 轮证伪）、`交易系统1.0`（V1.0–V2.2 正交去共线与动态对冲）与 `Self-Evolving_Trader`（价格行为 + 微观订单流 + 冻结价值区 + 期权偏度）验证的有效因子与风控机制，从架构层剔除全部已证伪项。
> - **深模块准则（Deep Modules）**：仅在**真正存在双线多态实现（Two-Adapter Rule）**的位置设立外部接缝（Seam）——即时点因果数据底座、组合资金分配与硬风控网关、不可变实验审计与统计推断、本地模拟盘与信号工作台；绝不强行把“A 股横截面整手撮合”与“日内逐棒/Tick 订单流撮合”拍平成浅薄的透传接口。
> - **安全与研究红线**：上游行情归档严格只读（SHA256 校验）；零交易私钥、零自动实盘发单；每次实验独占 `experiments/<UUID>/` 目录并通过独立 `verify` 审计；严禁将已查看历史样本（2020–2026）升级为独立封存集（Holdout）。

---

## 一、系统总体分层与四大共享接缝（Seams）

```mermaid
flowchart TD
    subgraph Upstream["只读上游数据源 (Read-Only Primary Data)"]
        D1["d:/交易系统/data/ashare (日线/季报TTM/股本/申万行业/指数/CH-3)"]
        D2["D:/MT5_K线数据 & D:/MT5_tick数据 (M15/H1 + 毫秒Tick)"]
        D3["Binance 公开归档与实时只读流 (K线/depth@100ms/aggTrade/永续OI/期权EAPI)"]
    end

    subgraph Seam1["接缝 1 · 时点因果数据底座 (ts2.data.CausalStore)"]
        A1["ASharePITAdapter (available_date < t 严格滞后与哈希核验)"]
        A2["MultiTFMicroAdapter (已收盘K线 close_time <= t + 序列连续性/过期熔断)"]
    end

    subgraph Engines["双线深度策略与撮合内核 (各自高内聚，拒绝伪抽象)"]
        subgraph TrackA["赛道 A · A股横截面正交多因子与对冲引擎 (ts2.equities)"]
            EA1["正交因子管道 (三维百分位秩 + 逐截面OLS去共线 VIF < 1.5)"]
            EA2["异构组合构建 (分档配方 + 10d双周快变量袖套 + 行业席位 + score_invvol + 新仓跳空过滤)"]
            EA3["A股实盘口径撮合与动态对冲 (整手/涨跌停/分期印花税/1%ADV + 60d滚动OLS Beta IM对冲)"]
        end
        subgraph TrackB["赛道 B · 多品种日内价格行为与微观结构引擎 (ts2.intraday)"]
            EB1["微观特征组 (EMA20/ATR14 + 冻结价值区accept/reject + 三层CVD背离 + 被动吸收 + 防晃点热力墙 + 期权RR25)"]
            EB2["防共线一票制聚合 & 23维分块宏平均经验卡检索 + 决策器接口 (Rule / Hybrid / LLM)"]
            EB3["结构铁律执行引擎 (区间与TP1 >= 3 ATR + RR1锁[1.0,1.5]调SL + TP1平半仓锁原SL博TP2 + Tick判先后)"]
        end
    end

    subgraph Seam2["接缝 2 · 跨策略资金配置与硬风控网关 (ts2.risk.PortfolioGate)"]
        R1["5%对角收缩协方差配置器 (允许留现的 Kelly / Mean-Variance / 风险平价)"]
        R2["组合硬限额网关 (日亏2%锁/回撤10%停/相关簇|ρ|>=0.85限40%/尾部2.5% CVaR<=1%)"]
        R3["A股专属风控叠加 (非对称下行半波动+MA60门控 + 60d corr<0.65 & beta<0.50 风格撕裂降杠杆)"]
    end

    subgraph Seam3["接缝 3 · 不可变实验审计与统计推断中心 (ts2.audit)"]
        V1["独占 UUID 实验账本 (protocol.json -> 标准Ledger/Orders -> complete.json SHA256)"]
        V2["独立核账器 verify (零前视 t_sig < t_fill / 现金非负 / 权益费用恒等式 / --replica 双跑逐字节一致)"]
        V3["统计推断与消融套件 (Bartlett HAC / 区块自助 / BY多重校正 / PBO / CH-3归因 / VIF / 单步反事实消融)"]
    end

    subgraph Seam4["接缝 4 · 本地模拟盘与离线交互看板 (ts2.desk)"]
        W1["状态化模拟账本 (A股月/双周整手调仓单生成器 + 多品种日内实时看盘状态机)"]
        W2["零外链暗黑交互门户 (portal.html 实验总览 + 因子IC/VIF/回撤解剖 + K线/热力墙/价值区回放)"]
    end

    D1 --> A1
    D2 --> A2
    D3 --> A2
    A1 --> TrackA
    A2 --> TrackB
    TrackA --> Seam2
    TrackB --> Seam2
    TrackA --> Seam3
    TrackB --> Seam3
    Seam2 --> Seam3
    Seam2 --> Seam4
    Seam3 --> W2
```

---

## 二、目录结构规划（`d:\交易系统2.0`）

采用单包模块化布局 `ts2/`（Python $\ge 3.11$，核心依赖仅 `numpy`、`pandas`、`pyarrow`、`scipy`，Web/流选配 `httpx`、`fastapi`、`websocket-client`，保持核心回测零网络依赖）：

```text
d:\交易系统2.0\
├── AGENTS.md                        # 仓库工作铁律（中文、只读上游、UUID实验、独立核账、禁止部署未封存策略）
├── pyproject.toml                   # 包定义 (ts2)、依赖与 pytest 配置
├── docs\
│   ├── EFFECTIVE_FACTORS_AND_INDICATORS.md  # [已交付] 三大前代系统有效因子与证伪避坑总表
│   ├── ARCHITECTURE_2_0.md                  # [本文档] 2.0 双线统一深模块架构与演进路线图
│   ├── RESEARCH_PROTOCOL_2_0.md             # 时点防前视、交易成本假设、多重检验与封存红线协议
│   ├── SPEC\                                # 各阶段预注册规格文档 (Phase 1 ~ Phase 5)
│   └── LOGS\                                # 实施与双跑核账日志 (YYYY-MM-DD.md)
├── ts2\
│   ├── __init__.py
│   ├── config.py                    # 只读上游路径映射、市值档常量、默认费率表与风控硬阈值
│   ├── data\                        # 【深模块 1】时点因果数据底座
│   │   ├── store.py                 # CausalStore 统一只读接口与 SHA256 清单校验
│   │   ├── ashare.py                # A股日线/未复权OHLCV/季报TTM/历史股本/时点行业/指数/CH-3加载器
│   │   └── intraday.py              # 多周期闭合K线 (close_time <= t)、MT5 Tick 与衍生品快照对齐加载器
│   ├── equities\                    # 【赛道 A】A股横截面正交多因子与期指对冲内核
│   │   ├── factors.py               # 精选有效因子集 (双核低波/ROE稳定性/金融修正质量/EP/BP/上影线/隔夜减日内/成交额CV)
│   │   ├── ortho.py                 # (date, band, industry) 百分位秩 + 逐截面 OLS 正交残差 + 实时 VIF 审计器
│   │   ├── portfolio.py             # 分档异构配方、10d双周频袖套、精确行业席位、score_invvol、留仓迟滞与新仓跳空过滤
│   │   ├── execution.py             # 未复权整手/科创200股、涨跌停拒单、分期印花税、0.1%~1% ADV上限、除权分红与退市核销
│   │   └── hedge.py                 # 60d 滚动 OLS 动态 Beta 对冲 (0.08死区 + 贴水计提) & 相关性坍塌 (<0.65) 风格撕裂监控
│   ├── intraday\                    # 【赛道 B】多品种价格行为、微观结构订单流与局回放内核
│   │   ├── microstructure.py        # 冻结价值区 accept/reject、三层波段CVD背离、被动吸收、批次OFI/深度恢复、防晃点热力墙、期权RR25
│   │   ├── aggregator.py            # 主动订单流“防共线一票制”合成器 & 23维六模块等权宏平均经验卡检索器
│   │   ├── deciders.py              # Decider 接缝：确定性规则基准 (RuleDecider)、混合门控 (HybridDecider)、LLM 价格行为决策器
│   │   └── engine.py                # 3 ATR 空间门控、RR1∈[1.0,1.5] 只调SL、TP1平半仓锁原SL博TP2、同棒Tick判先后与真实点差/滑点扣费
│   ├── risk\                        # 【深模块 2】跨策略资金分配与硬风控网关
│   │   ├── allocator.py             # 5% 对角收缩协方差允许留现的 Kelly / Mean-Variance / 风险平价跨袖套配置器
│   │   └── guard.py                 # 组合硬限额网关 (日亏2%/回撤10%/高相关簇40%/CVaR<=1%/非对称下行半波动叠加)
│   ├── audit\                       # 【深模块 3】不可变实验登记、独立核账与统计推断
│   │   ├── registry.py              # 独占 UUID 目录生命周期 (protocol.json -> 产物 -> complete.json / failed.json)
│   │   ├── verify.py                # 独立审计器 (时序零前视、现金非负、权益与费用逐日恒等式、--replica 双跑核对)
│   │   └── stats.py                 # Bartlett HAC、区块自助、BY FDR 校正、DSR/PBO、CH-3 归因、回撤四因子解剖、单步反事实消融
│   ├── desk\                        # 【深模块 4】本地模拟盘账本与零外链看板
│   │   ├── paper.py                 # 状态化本地模拟账本 (A股调仓单 CSV/MD + 日内多品种检查点恢复)
│   │   ├── portal.py                # 零外链单文件 HTML 交互研究门户与回放看板生成器
│   │   └── live_feed.py             # [选配隔离模块] 仅连接公开只读行情流 (Binance/MT5)，物理隔离任何下单能力
│   └── cli.py                       # 统一命令行入口 (equities-study, intraday-ablate, portfolio-gate, verify, portal, paper)
├── experiments\                     # 本地不可变实验产出目录 (<UUID>/ + portal.html)
├── paper_desk\                      # 本地模拟盘持久化工作区
└── tests\                           # 对齐深模块外部接口的测试套件（防前视篡改测试、双跑确定性、恒等式、边界风控）
```

---

## 三、核心深模块接口契约与关键升级点

### 3.1 `ts2.data`：把防前视锁进数据底座内部
- **外部接口极简**：
  - `store.load_ashare_panel(as_of=...) -> AShareSnapshot`
  - `store.load_intraday_context(symbol, base_tf, as_of=...) -> IntradayContext`
- **隐藏的深度实现**：
  1. 季报 TTM 流自动按 `max(statutory_deadline, actual_announcement_date) < signal_date` 截断，股本变更按 `max(effective_date, announce_date) < signal_date` 对齐；测试中篡改 `t+1` 起所有价格与财报，`t` 时刻因子值必须逐位不变。
  2. 多周期日内上下文强制过滤大周期 `close_time <= base_close_time`；微观流遇到时间断档或序列号跳变（`pu != lastUpdateId`）自动重置 CVD 起点或丢弃重建盘口，过期快照（盘口 $>90\text{s}$、逐笔流 $>120\text{s}$、期权/分布 $>180\text{s}$）直接置 `unavailable` 跳过，**严禁填 0 冒充中性信号**。

### 3.2 `ts2.equities`：直接落地“正交五维慢变量 + 双周快变量 + 风格撕裂保护”
相比 `交易系统1.0` V2.2 与 `交易系统` R24，2.0 在 A 股引擎做三项实质融合升级：
1. **固化正交因子库并彻底移除负贡献项**：
   - **彻底删除** `f_liquidity` 正向打分、`f_fund_mom`（盈利增速）、`RSI_14`、`new_smart_vol_spread` 等已证伪因子；
   - **主力慢变量五因子（全员 `VIF < 1.45`）**：
     - 双核低波 `f_lowvol_blend`（`0.5 * f_ivol + 0.5 * new_parkinson_vol` 行业内重排秩）
     - 跨期盈利稳健度 `new_roe_stability`（近 4–8 季 TTM ROE 负标准差）
     - 金融修正盈利质量 `f_quality_clean`（金融剔除现金流应计项）
     - 估值锚：`20-200` 亿用 `f_value_ttm`（E/P）；`200-500` 亿融合 `cand_bp`（B/P，继承 `交易系统` R16/R24 大盘 +456 bps 增益）
     - 正交微观抛压 `new_upper_shadow_ortho`（对 `f_ivol, new_parkinson_vol` 横截面 OLS 取残差）
   - **10 交易日双周频中盘快变量袖套（`50-200` 亿可选增强）**：纳入 `cand_overnight_rev`（隔夜动量减日内反转）与 `cand_turn_cv`（20 日成交额变异系数稳定性）。
2. **吸收 `交易系统` R20/R22 的“仅限新仓隔夜跳空过滤”**：
   - 在 `portfolio.build_targets` 中原生支持 `entry_gap_exclude_pct = 0.20`：剔除同行业近 20 日最大隔夜跳空 $|\text{Open}/\text{PreClose} - 1|$ 最高 20% 的**未持仓候选**，豁免在册持仓，零换手代价压降尾部跳空回撤。
3. **升级 V2.2 风格基差撕裂保护开关（可选预注册对照）**：
   - 在 `hedge.py` 的 60 日滚动 OLS 动态 Beta 对冲（`beta_deadband=0.08`）基础上，输出实时诊断指标 `rolling_corr_60` 与 `realized_beta_60`，提供预注册对照模式：当 `rolling_corr_60 < 0.65` 且 `realized_beta_60 < 0.50`（多空双杀型基差撕裂态）时切换至非对称下行保护或缩减空头过冲敞口。

### 3.3 `ts2.intraday`：补齐 `Self-Evolving_Trader` 缺失的定量消融与真实摩擦基准
针对 `Self-Evolving_Trader` 原仓库明确遗留的两大空白（*“辅助数据是否有帮助未评估”* 与 *“默认零点差/零滑点/零手续费”*），2.0 在保留其全部高价值机制的同时做工程级加固：
1. **固化六大有效微观与结构支柱 + 强制防共线“一票制”**：
   - 结构底盘：`EMA20` 斜率/同侧占比/`20 Gap Bars` + Wilder `ATR(14)` + 空间门槛 `≥ 3.0 ATR`；
   - 冻结价值区：突破前独立窗口 `[frozen_val, frozen_vah]` 的 `accept_above/below` 与 `reject_above/below` + `HVN (≥1.5×)` / `LVN (≤0.3×)`；
   - 订单流一票制聚合器（`FlowVoteAggregator`）：将 `Δ`、`imbalance`、三层 `CVD 背离`（20 根收盘 + 40 根影线扫损 + `1.0 ATR` 摆动锚点含尾端补偿）、批次 `OFI (1m/5m)`、永续 `taker_ratio` 归一为单一的 **主动流共振分 `[-1, +1]`** 与 **被动吸收标志 `ABSORPTION_CANDIDATE`**（失衡 $\ge 40\%$ + 推进 $\le 1\text{ spread}$ + 五档深度恢复 $\ge 70\%$），从代码层杜绝重复计票；
   - 盘口与期权波动背景：防晃点持续性热力墙（`≥ 2×` 中位数且连续 `≥ 3~40 min`）+ `±1 ATR` 挂单比 + 期权双边平值 `ATM IV` 与无外推 `RR25`（高 `ATM IV` + 高 `oi_change_pct` 自动提示放宽结构缓冲）。
2. **引入 `Decider` 接缝与定量消融实验台（`intraday-ablate`）**：
   - 提供确定性规则决策器 `RuleDecider`（纯价格行为结构 vs 逐项叠加冻结价值区 / 订单流一票 / 期权波动过滤）与 `LLMDecider` 共享完全相同的 `EpisodeEngine`；
   - 默认强制启用真实交易摩擦（如永续/黄金实盘点差 + 滑点 + 手续费，并内置 `2×` 摩擦压力路径），用单步反事实净差与整局期望 $E[R]$ 定量验证每一项微观因子的真实边际贡献！
3. **保留经 96 局验证的结构出场铁律**：
   - `RR1 ∈ [1.0, 1.5]` 越界只移 `SL` 不改 `Entry/TP1`；`TP1` 平半仓后**永久锁死原结构止损博 `TP2`（禁止移保本）**；同根 K 线止损止盈冲突优先用 Tick 序列判定先后。

### 3.4 `ts2.risk` & `ts2.audit`：双线共用的组合防火墙与审计底座
- **跨策略资金分配（`PortfolioGate`）**：无论是将“A 股中小盘 IM 对冲袖套 + A 股大中盘正交多头袖套 + 双周快变量袖套”组合，还是将“BTC/ETH/XAU 多品种日内与 1h 动量/突破袖套”组合，统一通过 **5% 对角收缩协方差允许留现的 Kelly / Mean-Variance / 风险平价分配器** 拟定目标权重，并过 **`RiskGuard`** 硬检查（日亏 2% 熔断、峰值回撤 10% 停机、$|\rho| \ge 0.85$ 相关簇上限 40%、年化波动 ≤15%、最差 2.5% 尾部 CVaR ≤1%）。
- **独立双跑审计（`verify`）**：每次运行必须通过 `ts2 verify <RUN1> --replica <RUN2>`，核验 SHA256 清单、零前视时序、非负现金以及日净值与交易费用的精确复利恒等式。

---

## 四、分阶段实施路线图（Roadmap）

| 阶段 | 里程碑名称 | 核心交付内容 | 验收标准（Definition of Done） |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **工程骨架、因果数据底座与独立审计器** | 初始化 `pyproject.toml`、`AGENTS.md`、`RESEARCH_PROTOCOL_2_0.md`；实现 `ts2.data`（只读挂载 `d:\交易系统\data\ashare` 与本地 K 线/Tick 归档，含 SHA256 与防前视截断）及 `ts2.audit`（UUID 注册器、`verify` 审计器、HAC/BY/PBO/VIF 统计引擎）。 | `pytest` 覆盖篡改未来数据零泄露测试、账本恒等式篡改拦截测试与双跑 SHA256 一致性测试全部通过。 |
| **Phase 2** | **赛道 A：A 股正交多因子 2.0 与动态对冲引擎** | 实现 `ts2.equities`：双核低波 `f_lowvol_blend`、`new_roe_stability`、`f_quality_clean`、`f_value_ttm`/`cand_bp`、`new_upper_shadow_ortho` + `10d` 双周快变量（`cand_overnight_rev`、`cand_turn_cv`）；集成行业席位、`score_invvol`、**仅限新仓隔夜跳空过滤 `entry_gap`** 与 60d 动态 Beta IM 对冲 + 风格撕裂监控。 | 在只读历史归档上双跑复现通过 `verify --replica`；全因子 `VIF < 1.5`；输出与 V2.0/R22 基线严格对齐的净收益、CH-3 归因与 3× 摩擦压力报告。 |
| **Phase 3** | **赛道 B：日内价格行为 + 微观订单流引擎与定量消融** | 实现 `ts2.intraday`：`EMA20/ATR14`、零泄露冻结价值区 `accept/reject`、三层波段 CVD 背离、被动吸收 `ABSORPTION`、批次 `OFI`/深度恢复、防晃点热力墙、期权 `ATM IV/RR25`、一票制聚合器、23 维宏平均经验卡检索及 `3 ATR / 半仓锁原SL` 扣费撮合引擎；实现确定性 `RuleDecider` 消融台与 `LLMDecider` 适配器。 | 篡改未收盘大周期与未来 Tick 零泄露测试通过；在真实手续费/点差及 2× 摩擦下跑通 `PA基准 vs +各微观因子` 的定量消融对照实验。 |
| **Phase 4** | **双线统一组合风控网关与资金配置层** | 实现 `ts2.risk`：5% 对角收缩协方差允许留现的 Kelly / Mean-Variance / 风险平价跨袖套分配器 + `RiskGuard` 硬限额网关（日亏/总回撤熔断、相关簇缩放、尾部 CVaR 限额、非对称下行半波动叠加、对冲相关性坍塌预警）。 | 极端压力合成场景与真实历史回撤期（如 2024 微盘冲击、2025 加密回撤、2026Q2 风格撕裂）下风控熔断与降仓行为 100% 符合确定性规格。 |
| **Phase 5** | **本地模拟盘工作台与零外链统一看板** | 实现 `ts2.desk`：A 股月/双周整手调仓清单生成器 + 日内多品种只读实时监控面板 + 零外链单文件暗黑交互总览门户 `experiments/portal.html`（集成净值、VIF 热力图、回撤解剖、K 线/价值区/热力墙回放）。 | 端到端离线模拟盘多期调仓零容量违规、检查点断电恢复一致，单文件 HTML 零外部请求离线可交互。 |
| **v2.1 深化** | **16 个月 4H/1D 因果重采样、8H 费率套利与双指数 IC+IM 对冲** | 实现 `resample_bars_causally`、`carry.py` 双腿摩擦 8H 套利、`hedge.py` 25% 断裂实质降敞口与市值匹配双指数（IC+IM）动态对冲、周末复利无损跨资产对齐及全族 HAC/BY-FDR/DSR/PBO 多重检验。 | `1h → 4h` 与原生归档误差 `< 1e-9`；赛道 A/B 与跨资产网关三套双跑 `--replica` 100% 复现。 |
| **v2.2 深化** | **无封顶 4H 趋势微观门控、亿元容量压测与 `doctor` 全局自检** | 实现 Maker/Taker 费率区分、`trend.py` 无封顶 4H 唐奇安趋势 + 吊灯止损微观门控、`capacity.py` 100万–1亿元 `1% ADV` 排队容量压测、`paper-plan` 时点因果期指手数核算与 `ts2.cli doctor`。 | `ETHUSDT` 4H 微观门控净收益跃升 4.4x（2x 摩擦仍 +8.20%）；1 亿元容量夏普留存率 97.8%；全局 `doctor` 零异常。 |
| **v2.3 深化** | **FIFO 红利税、离散整手期指 vs ETF 对冲现实、4H 参数高原与联合盯市** | 接入宽基 ETF（`510300/510500/512100`）与 `r6_dividend` 双层 SHA256 加载；实现 `hedging_reality.py`、`robustness.py`（48/48 全网格正夏普高原 + `MULTI` 多币自适应核心）、`paper-mark` 联合盯市、水下回撤双 SVG 与离线 CI。 | 锁定 1000万–4000万双指数离散整手黄金规模；`MULTI/4h/vol_adaptive_core` 1x/2x 夏普 1.750/1.555；26 项单测全绿。 |
| **v2.4 深化** | **正交现金派息因子消融与跨赛道一键联合简报工作台** | 实现 `dividend_alpha.py`（时点因果 TTM 股息率 + 横截面 OLS 正交派息意愿残差 `f_div_payout_ortho`，严守 `VIF < 1.5`）及 `briefing.py`（`ts2.cli briefing` 一键聚合双赛道因果状态与 `HRP` 风控权重）。 | 诚实量化 `100-200` 亿税后 +101 bps 增益与跨档边界（保持原旗舰默认配方不作后验挑选）；28 项测试与 26 批封印实验 `doctor` 全量 `healthy`。 |
| **v2.5 深化** | **跨周期 `4H+1H` 微观执行、税后中性动态配置与模拟盘逐日滚动回放** | 实现 `mtf_exec.py`（`4H` 信号 + `1H` 被动回踩 Maker 与主动订单流防踏空混合执行）、`neutral_allocator.py`（税后离散整手跨档残差下行半波动率配权 + 滞后 CH-3 自由现金计息）及 `walkforward.py`（`paper-roll` 跨月连续换仓与逐日联合盯市回放）。 | 定量揭示 `BTC` 回踩逆向选择 vs `ETH` 2x 摩擦混合执行反超（夏普 `1.980`）；自由现金计息零回撤增益 `+17.7 bps/年`、动态残差配权削减 2024 微盘回撤 21%；31 项测试与 30 批封印实验（510 策略路径）`doctor` 全量 `healthy`。 |
| **v3.1 (方向 2)** | **赛道 A 第二正交 Alpha 支柱证伪模块** | 新增独立只读研究模块 `ts2/equities/pillar2_alpha.py`（不修改配置锁），顺序 OLS 正交化检验残差动量、ROE/CFO 加速度与 CMF 资金流高点逼近度，双跑输出 VIF / RankIC / 正交性与 2000 万税后离散双支柱中性对比。 | 全配方 `VIF <= 1.442 < 1.5`、中性日收益相关 `0.527`（危机日 `0.486`），但正向残差动量（`t=-4.75`）与资金流（正交 `t=-3.01`）在 A 股显著反转，**诚实裁决不予晋升**。 |
| **v3.2 (方向 3)** | **赛道 B Top 10 多币截面扩展与 LOCO 审计** | 增强 `ts2/data/binance_sync.py` 并发安全同步与只读复用（`700/700` 份归档零缺失），新增 `ts2/intraday/cross_section.py`（套利轮动 / 反波动率趋势 / N 币自适应核心 / 分散化与 LOCO 审计）。 | 35 月全期 `UNIVERSE_10/vol_adaptive_core` 1x 夏普 **`1.260` vs 双币 `1.094`**、MaxDD **`-5.85%` vs `-6.35%`**、有效赌注数 **`9.58 / 10`**、LOCO 最低留存 **`84.1%`**、家族 `PBO = 0.0`；突破 **`100 / 100`** 批封印实验零失败。 |
| **v3.3 (方向 4)** | **离线 OMS/EMS 解耦与 TCA 滑点闭环** | 新增 `ts2/execution/` 子包（`oms.py` 状态机与哈希链、`ems.py` 双赛道离线适配器路由硬拦截、`tca.py` Perold IS 四维分解与混合 Maker 套利闭环）。 | 4,468 单双跑闭环 7 条哈希链 `100% valid`（拦截 3 单超 ADV）；A 股 `OPEN` IS **`6.02 bps`**；10 币套利低费率期混合 Maker 2x 由 **`-0.84%` 翻正至 `+1.99%`**；达到 **`103 / 103`** 批与 **`50 / 50`** 配对里程碑。 |
| **v3.3 假说检验** | **A 股“残差反转 + 资金流降温”原子拆解** | 新增 `ts2/equities/reversal_cooling_audit.py`（CLI `reversal-cooling-audit [--replica]`），拆分 3 原子并跑 1–6m 衰减、逐年 IC、1x–3x 摩擦压力与 2000 万税后离散中性线，裁决封顶防数据窥探。 | 组合裁决 **`REJECTED_FRICTION_OR_NO_INCREMENT`**（换手 `13.47x`），原子拆解证伪 `f_resid_rev_ortho` 并分离出 7 年全正候选 **`f_cmf_cool_ortho`**（3m `t=+4.75`）；系统达 **`104 / 104`** 批与 **`51 / 51`** 配对。 |
| **v3.4 (方向 5)** | **事件风险雷达接入 `RiskGuard` 与离线 OMS** | 新增 `ts2/risk/event_radar.py`（中英文词典+否定词防误报护栏+指数衰减+哈希链）与 `event_radar_audit.py`；向后兼容接入 `guard.py`、`oms.py`、`portfolio.py`。 | 26,332 条真实事件双跑零前视、`oms_gate_all_passed` 7/7、哈希链 `100% valid`；裁决 **`EVENT_RADAR_NEUTRAL_OR_MIXED`**（作单股硬黑名单/OMS 护栏，不常驻自动压仓）；系统达 **`106 / 106`** 批与 **`52 / 52`** 配对。 |
| **v2.9 深化** | **ST 三源盲区与退市核销压测、8H 套利黑天鹅压力与生产简报升级** | 接入只读 SHA256 校验 `gap_hf/st.zip.range` 与 `st/`；实现 `st_delist_audit.py`、`carry_stress.py`；`paper-plan` 增加非入侵式 `exec_hint` 拆单指引、`briefing` 优先消费 `production_gate_v28` 尾部风控与稳健性徽章。 | `st-delist-audit` 与 `intraday-carry-stress` 双跑 `replica_matched: true`；36/36 套利参数高原全正（黑天鹅 `MULTI +2.91%`）；40/40 离线单测与 52 批封印实验（760 策略路径）`doctor` 全量 `healthy`。 |
| **v2.10 深化** | **月边界独立行情交叉对账、模拟盘无风险计息与离线运营看板** | 接入只读 SHA256 校验 `boundary/`（192 期）与 `gap/`（315 份）；实现 `quote_reconcile.py`；`paper-roll` 新增 `--accrue-rf-cash` 滞后 CH-3 自由现金计息与 `paper-report` 零外链暗色运营看板。 | 144 月边界收盘 1bp 一致率 `100.00%`、替换后组合夏普留存 `100.00%`；45/45 离线单测与 54 批封印实验（768 策略路径）/ 5 套模拟盘账本 `doctor` 全量 `healthy`。 |
| **v2.11 深化** | **多持有期因子衰减审计、赛道 B 加密模拟盘与双赛道门户融合** | 实现 `factor_decay.py` 与 `crypto_paper.py`；`portal.html` 新增赛道 A+B 离线模拟盘账本总览直连看板；`doctor` 校验 `crypto_book.json`。 | `factor-decay-audit` 双跑 `replica_matched: true`；赛道 B 16m 模拟盘 `+9.67%`（夏普 `1.750`）；50/50 离线单测与 56 批封印实验（780 策略路径）`doctor` 全量 `healthy`。 |
| **v2.12 深化** | **跨赛道联合离线模拟盘与税后换手-成本帕累托前沿审计** | 实现 `joint_paper.py`（`joint-paper-roll`）与 `turnover_frontier.py`（`turnover-frontier`）；`portal.html` 与 `doctor` 纳管赛道 A+B+联合三类账本。 | `turnover-frontier` 双跑 `replica_matched: true`（`n30_ts2_hyst` 3x 留存 `94.6%`）；联合模拟盘夏普 `1.897`；全仓库 **60/60** 测试与 58 批封印实验（804 策略路径）`doctor` 全绿。 |
| **v2.13 深化** | **A 股因果状态机/2026 风格脱钩归因与跨赛道相关性归 1 压力审计** | 实现 `regime_diagnostics.py`（`regime-diagnostics`）与 `joint_stress.py`（`joint-stress-audit`）；CI Actions 升级至 `@v6`（Node 24）；门户/简报新增 5 张报表与 2 枚徽章。 | 两组双跑均 `replica_matched: true`；`vol_spike_2x_corr_07` 下 `hrp` 回撤削减 `+270bps`、CVaR 削减 `40.2%`；全仓库 **66/66** 测试与 62 批封印实验（856 策略路径）`doctor` 全绿。 |
| **v2.14 深化** | **A 股中性线因果风控叠层消融与赛道 B 多周期只读微结构信号看板** | 实现 `neutral_risk_overlay.py`（`neutral-overlay-audit`）与 `crypto_board.py`（`crypto-signal-board`）；门户嵌入看板直链并同步简报徽章。 | `neutral-overlay-audit` 双跑 `replica_matched: true`（`composite_causal_guard` 2026 回撤削减 `+903bps`、`corr_fracture_throttle` 夏普留存 `99.5%`）；全仓库 **72** 项测试与 64 批封印实验（880 策略路径）`doctor` 全绿。 |
| **v2.15 深化** | **A 股逐行业剔除 (LOSO) 与集中度审计 + 机构尽调白皮书** | 实现 `sector_concentration_audit.py`（`sector-concentration-audit`）与 `dossier.py`（`export-dossier`）；门户嵌入白皮书直链并同步简报徽章。 | 双跑 `replica_matched: true`（有效持股 `108.8`，剔除 Top-5 留存 `92.0%`，LOSO 中性最低留存 `79.0%`）；全仓库 **78** 项测试与 66 批封印实验（900 策略路径）`doctor` 全绿。 |
| **v2.16 深化** | **赛道 B 4H 执行退化/插针滑点压力审计与白皮书全支柱索引** | 向后兼容扩展 `trend.py` 并实现 `exec_stress.py`（`intraday-exec-stress`）；补全 `dossier.py` 全部真实 `track` 索引。 | 双跑 `replica_matched: true`（`MULTI` 8/8 全正，`combined_exec_swan` `+6.14%` / 夏普 `1.112`）；全仓库 **84** 项测试与 70 批封印实验（948 策略路径）`doctor` 全绿。 |
| **v2.17 深化** | **A 股月内四相位调仓运气/延迟衰减审计与一键日终流水线** | 实现 `rebalance_timing_audit.py`（`rebalance-timing-audit`）与 `ops_pipeline.py`（`daily-ops`）。 | 双跑 `replica_matched: true`（4 相位留存 `94.2%–99.5%`，`T+5` 留存 `95.1%`）；`daily-ops` 12.09s 全绿；全仓库 **90** 项测试与 72 批封印实验（972 策略路径）全绿。 |
| **v2.18 深化** | **A 股 LOFO/纯等权/±20% 权重扰动与全量实验深度审计** | 实现 `weight_perturbation_audit.py`（`weight-perturbation-audit`）与 `ledger_audit.py`（`audit-all`）。 | 双跑 `replica_matched: true`（纯等权留存 `94.9%`，±20% 扰动 `95.5%–101.4%`）；`audit-all` **74/74** 批与 **36/36** 配对全绿；全仓库 **96** 项测试全绿。 |
| **v2.19 深化** | **赛道 B 跨币混合层 48 组参数高原审计与未来封存集只读准入契约** | 向后兼容扩展 `robustness.py`，实现 `blend_sensitivity.py`（`intraday-blend-sensitivity`）与 `ingest_contract.py`（`check-ingest-readiness`）。 | 双跑 `replica_matched: true`（1x/2x 均 `48/48` 全正，`PBO=0.450`）；`audit-all` **76/76** 批与 **37/37** 配对全绿；全仓库 **103** 项测试全绿。 |
| **v2.20 深化** | **跨赛道 5 档资金规模联合可执行性审计与四大旗舰月度热力日历** | 实现 `joint_scale_audit.py`（`joint-scale-audit`）与 `calendar_report.py`（`calendar-report`）。 | 双跑 `replica_matched: true`（`2M` 宜 ETF、`10M` 期指门槛、`20M` 夏普 `2.434`）；`audit-all` **78/78** 批与 **38/38** 配对全绿；全仓库 **110** 项测试全绿。 |
| **v2.21 深化** | **跨赛道滚动漂移/CUSUM 衰减预警与可验证离线合规证据包** | 实现 `drift_monitor.py`（`drift-monitor`）与 `bundle_export.py`（`export-audit-bundle` / `verify-audit-bundle`）。 | 双跑 `replica_matched: true`（期末全 `NORMAL`，跨赛道 `0` 天越界）；证据包验包 `valid: true`；`audit-all` **80/80** 批与 **39/39** 配对全绿；全仓库 **117** 项测试全绿。 |
| **v2.22 深化** | **A 股 7 档极端执行压力审计与模拟盘 vs 封印研究逐日对账器** | 向后兼容扩展 `execution.py`，实现 `execution_stress_audit.py`（`ashare-exec-stress`）与 `paper_reconcile.py`（`paper-reconcile`）。 | 双跑 `replica_matched: true`（联合黑天鹅留存 `91.9%/85.8%`）；双模拟盘 `EXACT_MATCH`；`audit-all` **82/82** 批与 **40/40** 配对全绿；全仓库 **124** 项测试全绿。 |
| **v2.23 深化** | **期指贴水盈亏平衡/保证金压力审计与核心参数防漂移锁** | 透传 `margin_rate`，实现 `basis_stress_audit.py`（`basis-stress-audit`）与 `config_lock.py`（`check-config-lock`）。 | 双跑 `replica_matched: true`（平衡 `>13.5%`、ETF 临界 `9.80%`）；配置锁 `LOCK_INTACT`；`audit-all` **84/84** 批与 **41/41** 配对全绿；全仓库 **131** 项测试全绿。 |
| **v2.24 深化** | **赛道 A 跨市值带风险归因与赛道 B 逐笔交易级诊断/蒙特卡洛压测** | 实现 `band_attribution_audit.py`（`band-attribution-audit [--replica]`）与 `trade_diagnostics.py`（`intraday-trade-diagnostics [--replica]`）。 | 双跑 `replica_matched: true`（4 带 `effective_n_risk=3.961`、崩盘日相关 `0.928`；合池 105 笔 `PF=1.364`、P95 回撤 `-6.27%`）；`audit-all` **88/88** 批与 **43/43** 配对全绿；全仓库 **138** 项测试全绿。 |
| **v2.25 深化** | **跨赛道再平衡/划转延迟压力审计与全系统健康总览仪表板** | 实现 `rebalance_friction_audit.py`（`joint-rebal-audit [--replica]`）与 `status_summary.py`（`status-summary [--strict]`）。 | 双跑 `replica_matched: true`（`delay_3d_25bps` 留存 `89.0%/93.4%`）；`status-summary --strict` `ALL_GREEN`；`audit-all` **90/90** 批与 **44/44** 配对全绿；全仓库 **145** 项测试全绿。 |
| **v2.26 深化** | **赛道 A 跨期 VIF/相关稳定性与赛道 B 24/7 时段会话归因** | 实现 `factor_correlation_stability.py`（`factor-corr-audit [--replica]`）与 `funding_seasonality_audit.py`（`intraday-seasonality-audit [--replica]`），对齐 `status_summary.py` 键名。 | 双跑 `replica_matched: true`（揭示 2026 防御因子共线性上漂；三大开仓会话全部正 PF）；`audit-all` **94/94** 批与 **46/46** 配对全绿；全仓库 **152** 项测试全绿。 |
| **v3.0-alpha 阶段 1** | **方向 1：增量封存同步、一次性评估网关与哈希链前向影子盘** | 实现 `binance_sync.py`（`sync-crypto-holdout`）、`holdout_eval.py`（`eval-crypto-holdout [--replica]`）与 `shadow_book.py`（`shadow-init/step/report`）。 | 离线合成 8 项单测全过；`--dry-run` 精准规划 8 个官方归档 URL；`check-config-lock` `LOCK_INTACT`、`status-summary --strict` `ALL_GREEN`；全仓库 **160** 项测试全绿。 |
| **v2.6 深化** | **15m 被动 Maker 回归破局、Carino 回撤四因子解剖与门户双跑配对大盘** | 实现 `maker_reversal.py`（15m 冻结价值区边缘双边被动 Maker 限价回归）、`drawdown_anatomy.py`（Top-5 水下回撤 Carino 四因子精确归因 + 四大历史危机压力矩阵）及 `portal.py` 主/复现 SHA256 自动折叠配对矩阵与旗舰记分卡。 | `ETHUSDT` 15m 总摩擦削减 62.5%、净收益由 `-10.94%` 逆转为 `+3.63%`（夏普 `1.845`）；34 项单测全绿，34 批封印实验（17 组双跑 100% 配对、554 条策略路径）`doctor` 全量 `healthy`。 |
| **v2.7 深化** | **二梯队储备因子 RankIC/税后消融、A 股 5m 日内拆单审计与 1H 时序动量证伪对照** | 实现 `factor_expansion.py`（净回购 `f_no_dilution_ortho`、VWAP 成本支撑 `f_vwap_dev_ortho`、异常换手降温 `f_abn_turn_ortho`，全员 `VIF < 1.5`）、`intraday_exec_audit.py`（469 份 `r5_bars` T+1 日内 5m 四算法滑点审计）、`ts_momentum.py`（1H 滚动分位数多尺度动量/突破与三支柱证伪对照），并消除 `hedging_reality.py` 跨进程集合遍历 1-ULP 浮点抖动。 | 揭示 A 股月初调仓日内非对称正漂移（买单宜开盘/早盘，卖单 VWAP/早盘 TWAP 增厚 `+6.18 ~ +12.89 bps`）、双周频 VWAP/异常换手 2023–2026 增量与 1H 高频动量高摩擦证伪（PBO `0.600`）；37 项单测全绿，42 批封印实验（650 条策略路径）`doctor` 全量 `healthy`。 |
| **v2.8 深化** | **A 股跨数据源/证监会行业结构稳健性审计与跨赛道税后实盘风险网关** | 实现 `structural_invariance.py`（`r3_filings` 直接现金流量表 × `r3_sector` 证监会 CSRC 18 行业组 2×2 税后消融）与 `production_gate.py`（2000 万税后离散 `IC+IM` + 多币 `MULTI` 核心 1x/2x 联合摩擦压测 + 2,000 次环形区块自助 VaR/CVaR 尾部风险表面）。 | 全 4 套结构变体 `VIF < 1.49`、8 条路径全过 BY-FDR（纯多头跨源日相关 `0.991–0.998`，夏普留存 `95.8%–97.2%`）；税后 `prod_gate/hrp/cost_1x` 夏普 `1.897`（MaxDD `-0.94%`，PBO `0.050`，2x 留存 `70.8%`）；40 项单测全绿，46 批封印实验（698 条路径）`doctor` 全量 `healthy`。 |
