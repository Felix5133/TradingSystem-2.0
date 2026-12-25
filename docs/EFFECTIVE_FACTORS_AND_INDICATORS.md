# 三大交易系统有效因子、核心指标与实证避坑总览

> **调研范围（只读核验，全部结论溯源至一手源码与已审计实验产物）**
> 1. **`d:\交易系统`**：A 股 24 轮严格证伪研究（Round 1–Round 24，双跑哈希核账 + 真实交易摩擦）+ 加密货币 USD-M 永续合约探索/自动因子发现/组合风控框架 + A 股宽基 ETF 择时检验。
> 2. **`d:\交易系统1.0`（`ashare_quant`）**：在 `d:\交易系统\data\ashare` 时点数据底座上演进至 **V2.2** 的 A 股多因子与组合工程体系（涵盖 V1.0 重构、V1.1 全四档泛化、V1.2 CH-3 归因与风控、V1.3 IM/IC 动态 Beta 对冲与非对称下行风控、V1.4 10 维正交因子挖掘、V1.5 10 交易日双周频调仓、V1.6 12 维二代因子实验室、V1.7–V1.8 分档异构旗舰组合、V2.0 正交去共线 VIF 审计、V2.1 延迟/容量/3×摩擦压力测试、V2.2 2026 回撤解剖）。
> 3. **`d:\Self-Evolving_Trader`**：面向加密永续/现货及 MT5（黄金 XAUUSD 等）的 **Al Brooks 价格行为（PA）+ 实时微观结构订单流 + 动态成交量分布 + 期权波动率偏度 + 防晃点挂单热力墙 + 23 维经验卡检索** 自进化交易系统。

---

## 一、三大系统定位与有效因子全景矩阵

| 维度 | `d:\交易系统`（24 轮基线 + Crypto 网关） | `d:\交易系统1.0`（V1.0–V2.2 旗舰多因子） | `d:\Self-Evolving_Trader`（PA + 微观订单流） |
| :--- | :--- | :--- | :--- |
| **交易标的与频率** | A 股分市值档月频调仓；BTC/ETH 永续 15m/1h/4h–6h | A 股四档市值（20–50 / 50–100 / 100–200 / 200–500 亿）月频 & 10 交易日双周频 + IM/IC 期指日频监控 | BTC/ETH/SOL/XAU 等永续/现货/MT5，M15 主周期 + H1 大周期 + 秒/分钟级盘口与逐笔流 |
| **最核心 Alpha 来源** | 低波动 + 盈利质量（防价值陷阱安全垫）+ E/P + 大档 B/P + 新仓隔夜跳空过滤 | 特质低波 `f_ivol` + Parkinson 高低振幅低波 + 跨期 TTM ROE 稳定性 + 正交化上影线反转 + T+1 隔夜减日内反转 + 成交额稳定性 | 价格行为周期与关键结构 + 冻结价值区 `accept/reject` + 三层波段 CVD 背离 + 被动吸收 `ABSORPTION` + 批次 `OFI` |
| **最核心风控/工程增益** | 行业中性席位配额、`2x` 留仓缓冲、仅限新仓跳空过滤、5% 收缩协方差 Kelly/MV 分配、10% 回撤熔断 | 横截面逐期 OLS 正交去共线（`VIF ≤ 1.45`）、分市值档异构配权、60 日滚动 OLS 动态 Beta 对冲、60 日滚动相关性 `< 0.65` 风格撕裂预警、非对称下行半波动风控 | 硬性空间门槛 `TP1 ≥ 3 ATR`、`RR1 ∈ [1.0, 1.5]` 锁止损、**TP1 平半仓+剩半仓锁原止损博 TP2**、主动流指标防共线“一票制”、防 Spoofing 持续性热力墙、期权 `ATM IV + RR25` 波动定调 |

---

## 二、A 股横截面选股有效因子库（`交易系统` + `交易系统1.0` 交叉验证）

### 2.1 时点防前视（Point-in-Time）与横截面预处理黄金准则

两套 A 股系统的实证共同证明：**预处理与时点对齐对净收益的影响不亚于因子本身**。

1. **严格因果财报与股本滞后**：
   - 季报/TTM 数据必须满足 `available_date < signal_date`（法定披露下限与实际公告/更新日期取最晚者），报告期距信号日 `1 ~ 730` 天（年报 `1 ~ 1095` 天），净资产 `q_book > 0`；总市值严格使用**生效与公告较晚者早于决策日的总股本 × 未复权收盘价**，严禁使用当前上市名单或流通市值替代。
   - 源码：[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L46-L70)、[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L207-L239)、[d:/交易系统/docs/CN_SELECTION.md](file:///d:/交易系统/docs/CN_SELECTION.md#L7-L23)。
2. **合格池硬门槛（替代正向流动性打分）**：
   - 非 ST、当日未停牌、过去 60 交易日至少 55 个有效收益、过去 20 交易日至少 18 天有成交且 **20 日成交额中位数 `ADV_20 ≥ 1000 万元`**。
3. **三维分组百分位秩标准化**：
   - 所有原始特征在 `(date, band, industry)`（信号日 × 市值档 × 时点申万/证监会行业）内部计算百分位秩 `rank(pct=True)`，一步完成去极值、市值分层与行业中性化（[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L183-L285)）。
4. **逐截面 OLS 正交去共线（V2.0 关键突破）**：
   - 对存在共线性的微观/波动类新因子，在每个 `(date, band)` 横截面上对既有基底因子做带截距 OLS 回归取残差，再在 `(date, band, industry)` 内重排百分位秩，可将方差膨胀因子 **VIF 从 `3.55 ~ 4.84` 压降至 `1.011 ~ 1.447`**，完全消除跨日信息泄露（[d:/交易系统1.0/ashare_quant/factor_mining.py](file:///d:/交易系统1.0/ashare_quant/factor_mining.py#L223-L236)、[d:/交易系统1.0/ashare_quant/study_v20.py](file:///d:/交易系统1.0/ashare_quant/study_v20.py#L51-L85)、[vif_audit.csv](file:///d:/交易系统1.0/experiments/a3e9a8a0a5a848c283d8611fcb8e24fa/vif_audit.csv)）。

---

### 2.2 第一梯队：核心慢变量 Alpha 因子（高持久性、全周期底盘）

#### 1）特质低波因子 `f_ivol`（全系统单因子表现第一）
- **数学定义**：在信号日 $t$ 取过去 60 个交易日（至少 50 个有效日）复权日收益 $r_{i,\tau}$，对同期沪深 300 日收益 $r_{m,\tau}$ 及**留一法（Leave-One-Out）同行业等权日收益** $r_{\text{ind}(-i),\tau}$ 做时序 OLS 回归：
  $$r_{i,\tau} = \alpha_i + \beta_{m,i} r_{m,\tau} + \beta_{\text{ind},i} r_{\text{ind}(-i),\tau} + \varepsilon_{i,\tau}, \quad \text{IVOL}_{i,t} = \sqrt{\frac{1}{n - p}\sum \varepsilon_{i,\tau}^2}$$
  取 `-IVOL` 在 `(date, band, industry)` 内排百分位秩（样本不足 50 日回退至 60 日总波动 `vol`）。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L84-L180)（向量化高速版见 `ashare_quant/biweekly.py`）。
- **经济机理**：剥离大盘 Beta 与行业轮动共因后，纯粹度量个股特质投机热度与博彩溢价；A 股高特质波动股长期受散户追捧而高估，低特质波动股具备稳健超额。
- **实证表现**（2020–2025 共 72 个月 + 2026.01–09 样本外）：
  - 四档池化月均 **RankIC = `+0.0933`**，**ICIR = `+0.827`**，Bartlett HAC **$t = +11.27$**，多空月毛差 `+1.20%`，2026 样本外池化 IC = `+0.0445`。
  - 分市值档 IC：`20-50` 亿 `+0.1072`（ICIR `0.919`, $t=13.54$）；`50-100` 亿 `+0.1117`（ICIR `0.907`, $t=12.60$）；`100-200` 亿 `+0.0889`（ICIR `0.637`, $t=8.06$）；`200-500` 亿 `+0.0656`（ICIR `0.543`, $t=5.12$）。
  - 相比传统 60 日总波动率 `low_vol`，升级为 `f_ivol` + 金融修正质量后，`200-500` 亿档年化净收益从 `6.61%` 提升至 `9.67%`，最大回撤从 `-29.25%` 降至 `-24.41%`（[docs/LOGS/2026-12-20.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-20.md#L33-L48)）。

#### 2）Parkinson 高低振幅低波 `new_parkinson_vol` 与双核低波融合 `f_lowvol_blend`
- **数学定义**：利用过去 20 个交易日（至少 15 个有效正交易日）未复权日内最高价 $H_{i,\tau}$ 与最低价 $L_{i,\tau}$：
  $$\text{Parkinson}_{i,t} = -\sqrt{\frac{1}{4 \ln 2} \cdot \text{mean}_{\tau \in [t-19, t]}\left(\ln\frac{H_{i,\tau}}{L_{i,\tau}}\right)^2}$$
  V2.0 进一步构造**双核低波融合因子**：`raw_blend = 0.5 * f_ivol + 0.5 * new_parkinson_vol`，再在行业内排百分位秩得 `f_lowvol_blend`。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_lab_features.py](file:///d:/交易系统1.0/ashare_quant/factor_lab_features.py#L254-L257)、[d:/交易系统1.0/ashare_quant/study_v20.py](file:///d:/交易系统1.0/ashare_quant/study_v20.py#L56-L61)。
- **经济机理**：收盘价波动率无法识别“收盘平静但盘中大幅拉砸分歧”的隐性风险；高低价范围波动率估计效率在理论上约为收盘波动率的 5 倍。
- **实证表现**（[lab_summary.csv](file:///d:/交易系统1.0/experiments/591750c4f79b46bba93413b4d38f0952/lab_summary.csv)）：
  - 四档池化原始 **RankIC = `+0.0963`**（ICIR `0.773`；`50-100` 亿档达 `+0.1177` / ICIR `0.885`）。
  - 对既有 **7 因子全集正交后**，残差 **RankIC 仍达 `+0.0266`**（ICIR `0.418`, **$t = +3.83$**, **BY $q = 0.0016$**）。
  - 因与 `f_ivol` 秩相关达 `0.765`（并存时 VIF 达 `4.844`），在 V2.0 中合成 `f_lowvol_blend` 后 **VIF 降至 `1.147`**，助力 `100-200` 亿 `v20_ortho_strict_smooth` 创出历史年化 `13.49%`、夏普 `0.79`、换手 `4.94x`、2026 OOS `+4.06%`（同池 `-1.81%`）。

#### 3）跨期 TTM ROE 稳定性 `new_roe_stability`（V1.6 因子实验室唯一 A 级因子）
- **数学定义**：在严格满足 `available_date < signal_date` 的历史季报流中，按独立报告期末 `period_end` 去重保留每个报告期最新已知的 `q_roe = q_profit / q_book`，取最近 4 至 8 个独立季度的样本标准差相反数：
  $$\text{ROE\_Stab}_{i,t} = -\text{std}_{ddof=1}\left(\{\text{ROE}^{\text{TTM}}_{i, k}\}_{k=\text{latest } 4..8}\right)$$
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_lab_features.py](file:///d:/交易系统1.0/ashare_quant/factor_lab_features.py#L156-L185)。
- **经济机理**：过滤周期顶点脉冲式暴增的伪高 ROE（周期价值陷阱），锁定盈利护城河长期平稳的现金牛企业。
- **实证表现**（[lab_summary.csv](file:///d:/交易系统1.0/experiments/591750c4f79b46bba93413b4d38f0952/lab_summary.csv)）：
  - 覆盖率 `98.5%`，月秩自相关高达 **`0.966`**（极低换手慢变量），与既有 7 因子最大相关性仅 **`0.238`**（高度正交，VIF 仅 `1.073`）。
  - 池化原始 IC `+0.0262`（ICIR `0.490`），对 **7 因子正交残差 IC = `+0.0142`**（ICIR `0.341`, **$t = +3.07$**, **BY $q = 0.0199$**），`50-100` 亿档 7 因子残差 $t = +4.35$（BY $q = 0.0007$），2026 OOS 原始 IC `+0.0194` / 残差 IC `+0.0090`。
  - 在 `100-200` 亿档仅加入该因子（`v17_roe_add_eq`）即将 2020–2025 年化从 `11.24%` 提升至 `13.34%`、夏普 `0.65 → 0.76`，2026 OOS 从 `-6.00%` 扭亏至 `+1.19%`（[docs/LOGS/2026-12-20.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-20.md#L211-L216)）。

#### 4）TTM 盈利收益率 `f_value_ttm`（E/P）
- **数学定义**：滚动四季归母净利润除以信号日总市值 $\text{EP}_{i,t} = \frac{q\_profit_{i,t}}{MV_{i,t}}$（允许亏损股参与连续负向排序，避免截断偏差），行业内排百分位秩。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L276-L277)、[d:/交易系统/docs/CN_SELECTION.md](file:///d:/交易系统/docs/CN_SELECTION.md#L10-L12)。
- **实证表现**：
  - `交易系统1.0` 四档池化 **RankIC = `+0.0415`**（ICIR `0.446`, HAC **$t = +4.30$**），2026 OOS 池化 IC = `+0.0329`（`50-100` 亿 IC `+0.0509`, $t=5.59$；`100-200` 亿 `+0.0425`, $t=3.66$）。
  - `交易系统` Round 24 权重敏感性实验证明：在 `200-500` 亿五因子组合中，一旦削减估值（E/P + B/P）权重（从各 `20%` 降至 `12.5%` 或 `10%`），历史净年化从 `10.52%` 跌至 `7.91%~8.63%`，最大回撤从 `-20.01%` 恶化至 `-28.28%~-30.30%`（[docs/CN_ROUND24_RUN.md](file:///d:/交易系统/docs/CN_ROUND24_RUN.md#L15-L24)）。

#### 5）金融口径修正盈利质量 `f_quality_clean`（“低单因子 IC、高组合必要性”的典范）
- **数学定义**：
  - 非金融行业：TTM ROE $\frac{q\_profit}{q\_book}$ 与负向 Sloan 应计项（即经营现金流溢余）$\frac{q\_cash - q\_profit}{q\_book}$ 的行业内百分位秩等权均值；
  - 金融行业（银行、非银金融）：因金融企业经营现金流受存贷款/准备金口径扭曲，跳过现金流应计项，仅取 TTM ROE 的行业内百分位秩。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L269-L275)。
- **实证表现与关键教训**：
  - 单因子池化 RankIC 仅 `+0.0146`（HAC $t = +2.13$；在 `100-200` 亿为 `+0.0203~0.0219`）。
  - **但 `交易系统` Round 7 反向剪枝实验揭示了极其重要的组合机理**：尝试因“IC 低于 0.03”而删去 `quality` 时，`100-200` 亿组合扣费年化从 **`13.52%` 暴跌至 `10.90%`（-262 bps）**，夏普从 `0.807` 跌至 `0.684`，最大回撤加深 `2.63%`；`200-500` 亿年化也下跌 `-102 bps`、换手上升（[docs/CN_ROUND7_RUN.md](file:///d:/交易系统/docs/CN_ROUND7_RUN.md#L13-L21)）。原因是质量因子在低波+低估值组合中充当了**剔除财务造假、现金流枯竭与周期破产股的非线性安全垫**。

#### 6）TTM 账面市值比 `cand_bp` / `book_price`（B/P，大中盘专属慢变量锚）
- **数学定义**：$\text{BP}_{i,t} = \frac{q\_book_{i,t}}{MV_{i,t}}$，行业内百分位秩。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_mining.py](file:///d:/交易系统1.0/ashare_quant/factor_mining.py#L194-L219)、`d:\交易系统\scripts\cn_book_price.py`。
- **实证表现**（两套系统高度一致）：
  - 月秩自相关高达 **`0.974`**（换手极低），池化原始 IC `+0.0579`（$t=4.97$），对 4 核心因子正交残差 IC `+0.0221`（$t=2.70$, 最小 BY $q=0.0016$），2026 OOS 残差 IC `+0.0157`。
  - **市值档分化显著**：在 `交易系统` Round 16 中，加入 20% `book_price` 使 **`200-500` 亿大中盘扣费年化从 `6.31%` 跃升至 `10.87%`（+456 bps）**，夏普 `0.430 → 0.663`，最大回撤从 **`-31.33%` 压缩至 `-21.17%`**，年换手从 `6.30x` 降至 `5.73x`（在 `交易系统1.0` V1.4 `200-500` 亿 `v14_slow4` 中同样将年化从 `6.56%` 提升至 `9.26%`）；但在 `100-200` 亿及更小市值档单独高权加入则无显著增益甚至微降（[docs/CN_ROUND16_RUN.md](file:///d:/交易系统/docs/CN_ROUND16_RUN.md#L16-L27)）。

---

### 2.3 第二梯队：微观结构与量价反转快变量因子（需正交化或配双周频调仓）

#### 7）正交化上影线抛压反转 `new_upper_shadow_ortho`
- **数学定义**：
  1. 先计算过去 20 交易日（$\ge 15$ 有效日）日内上影线占收盘价比例均值的相反数：
     $$\text{UpperShadow}_{i,t} = -\text{mean}_{\tau \in [t-19,t]}\left(\frac{\max(H_{i,\tau} - \max(O_{i,\tau}, C_{i,\tau}), 0)}{C_{i,\tau}}\right)$$
     并在 `(date, band, industry)` 内排百分位秩得 `new_upper_shadow`。
  2. **横截面去共线**：在每个 `(date, band)` 内将 `new_upper_shadow` 对 `(f_ivol, new_parkinson_vol)` 做 OLS 回归取残差，再在 `(date, band, industry)` 内排百分位秩得 `new_upper_shadow_ortho`。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_lab_features.py](file:///d:/交易系统1.0/ashare_quant/factor_lab_features.py#L235-L239)、[d:/交易系统1.0/ashare_quant/study_v20.py](file:///d:/交易系统1.0/ashare_quant/study_v20.py#L51-L55)。
- **经济机理**：连续长上影代表盘中拉高派发、上方套牢盘抛压沉重；上影极短代表收盘承接扎实。直接用原始值会混入振幅波动率（与 Parkinson 相关 `0.847`，VIF `3.549`），正交化后提取出**纯粹的 K 线不对称抛压信息**。
- **实证表现**：
  - 原始池化 IC `+0.0814`（`50-100` 亿达 `+0.1000`），7 因子正交残差 IC `+0.0171`（$t = +2.70$, BY $q = 0.051$）。
  - V2.0 正交化后 **VIF 从 `3.549` 骤降至 `1.011`**（与全库最大相关性仅 `0.090`），使 `v20_ortho_shadow_smooth` 在 `20-50` 亿（年化 `24.69%`）、`50-100` 亿（年化 **`20.08%`**, 夏普 `1.01`, 同池 IR `0.831`）与 `200-500` 亿（年化 `10.26%`, 夏普 `0.659`）全面超越未正交版（[docs/LOGS/2026-12-21.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-21.md#L38-L45)）。

#### 8）A 股 T+1 隔夜动量减日内反转 `cand_overnight_rev`
- **数学定义**：利用过去 20 交易日（$\ge 15$ 有效日）开盘/昨收与收盘/开盘对数收益：
  $$f_{\text{ov\_rev}, i, t} = \sum_{\tau=t-19}^{t} \ln\frac{O_{i,\tau}}{\text{PreC}_{i,\tau}} - \sum_{\tau=t-19}^{t} \ln\frac{C_{i,\tau}}{O_{i,\tau}}$$
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_mining.py](file:///d:/交易系统1.0/ashare_quant/factor_mining.py#L84-L120)。
- **经济机理**：A 股 T+1 制度下，集合竞价隔夜跳空更多反映知情资金与机构隔夜信息定价（正向延续），而盘中日内冲高更多反映散户追涨情绪（随后强烈均值回归）。两者相减同时捕获“隔夜知情动量 + 日内散户反转”。
- **实证表现**：
  - 池化原始 IC `+0.0546`（ICIR `0.729`, $t=6.63$），对 4 核心因子正交残差 **IC = `+0.0278`**（ICIR `0.690`, **$t = +5.56$**，**全四档 100% 通过 40 项 BY 多重校正**），**2026 样本外原始 IC 高达 `+0.1147`、残差 IC `+0.0575`**！
  - **关键频率匹配发现**：月秩自相关仅 `0.142`（快变量）。在月频高权重下会推高小盘换手；但在 V1.5 **10 交易日双周频（`bw_v15_fast`）** 下，`50-100` 亿扣费年化达 **`19.95%`**（同池 IR 突破 **`1.006`**），`100-200` 亿年化从 `11.24%` 跃升至 **`14.53%`**（[docs/LOGS/2026-12-20.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-20.md#L168-L185)）。

#### 9）20 日成交额稳定性 `cand_turn_cv`
- **数学定义**：过去 20 交易日成交额变异系数的相反数 $f_{\text{turn\_cv}, i, t} = -\frac{\text{std}_{20}(\text{Amount}_{i,\tau})}{\text{mean}_{20}(\text{Amount}_{i,\tau})}$。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factor_mining.py](file:///d:/交易系统1.0/ashare_quant/factor_mining.py#L126-L129)。
- **经济机理**：突发脉冲式放量往往对应题材炒作见顶与筹码松动；成交额平稳代表机构常态化换手、无游资过度拥挤。
- **实证表现**：
  - **与现有因子最大相关性仅 `0.217`（正交性极佳）**；池化原始 IC `+0.0436`（**原始 ICIR 高达 `+0.854`**, $t = +8.52$），正交残差 IC `+0.0177`（ICIR `+0.485`, **$t = +4.09$**, 最小 BY $q = 0.0000$），2026 OOS 原始 IC `+0.0604` / 残差 IC `+0.0411`。月秩自相关 `0.093`，同样适合双周频或低权重配置。

#### 10）20 日留一法行业残差反转 `f_rev_20d`
- **数学定义**：$\text{rev\_20d}_{i,t} = -\left(R^{(20)}_{i,t} - \frac{1}{N_{\text{ind}}-1}\sum_{j \in \text{ind}, j \neq i} R^{(20)}_{j,t}\right)$，其中 $R^{(20)}_{i,t} = \prod_{\tau=t-19}^t (1 + r_{i,\tau}) - 1$。
- **源码位置**：[d:/交易系统1.0/ashare_quant/factors.py](file:///d:/交易系统1.0/ashare_quant/factors.py#L140-L177)。
- **实证表现**：池化 RankIC `+0.0443`（ICIR `0.432`, $t = +4.03$），**2026 OOS 池化 IC 高达 `+0.0900`**。注意：`交易系统` Round 16 证实未做平滑缓冲时单独给 20% 权重会使年换手升至 `10x~11x` 侵蚀净收益；必须像 `v11_clean4_smooth` 那样限定 `15%` 低权并搭配留仓平滑奖励（`holding_bonus=0.06~0.08`），在 `50-100` 亿档实现年化 `19.17%`、2026 OOS `+7.20%`。

#### 11）储备观察级有效因子（B 级正交正向）
- **VWAP 成本支撑偏离 `new_vwap_dev`**：$\text{mean}_{20}\left(\ln\frac{\text{Amount}/\text{Volume}}{\text{Close}}\right)$（单日截断 $|\cdot| \le 0.25$），衡量收盘跌破当日均价成本后的回补弹性；4 核心残差 IC `+0.0122`（$t=2.18$），**2026 OOS 原始 IC 达 `+0.0924`**（[factor_lab_features.py](file:///d:/交易系统1.0/ashare_quant/factor_lab_features.py#L241-L246)）。
- **异常换手收缩 `cand_abn_turn`**：$-\ln(\text{mean\_amt}_{20} / \text{mean\_amt}_{60})$；4 因子残差 IC `+0.0221`（$t = +3.86$, BY $q=0.0000$）（[factor_mining.py](file:///d:/交易系统1.0/ashare_quant/factor_mining.py#L123-L126)）。
- **12 个月净股本稀释/回购 `new_share_issuance`**：$\text{clip}(-\ln(\text{shares}_t / \text{shares}_{t-365\text{d}}), -1, 1)$；7 因子残差 IC `+0.0052`（$t=2.11$），月秩自相关 `0.905`，规避定增/转股稀释（[factor_lab_features.py](file:///d:/交易系统1.0/ashare_quant/factor_lab_features.py#L345-L358)）。

---

### 2.4 A 股组合构建、对冲与风控最有效指标与规则

1. **分市值档异构因子配权（V1.8 & V2.0 核心结论）**：
   - **小盘 `20-50` 亿**（散户博弈剧烈、换手摩擦敏感）：极简慢变量三因子 `v11_def3 = 0.45*f_ivol + 0.25*f_quality_clean + 0.30*f_value_ttm`（2020–2025 年化 **`26.10%`**，夏普 **`1.14`**，CH-3 纯 Alpha **`+13.42%`**, $t=4.22$）或 `v20_ortho_shadow_smooth`（年化 `24.69%`）。
   - **中小盘 `50-100` 亿**：去共线六因子 `v20_ortho_shadow_smooth = 0.20*f_ivol + 0.20*new_parkinson_vol + 0.15*new_upper_shadow_ortho + 0.15*f_quality_clean + 0.15*f_value_ttm + 0.15*new_roe_stability`（年化 **`20.08%`**，夏普 **`1.01`**，同池 IR **`0.831`**）。
   - **中大盘 `100-200` 亿**：严格低 VIF 五因子 `v20_ortho_strict_smooth = 0.35*f_lowvol_blend + 0.10*new_upper_shadow_ortho + 0.20*f_quality_clean + 0.20*f_value_ttm + 0.15*new_roe_stability`（年化 **`13.49%`**，夏普 **`0.79`**，最大回撤 `-20.40%`，年换手仅 **`4.94x`**，2026 OOS **`+4.06%`**）。
   - **大中盘 `200-500` 亿**：`v20_ortho_shadow_smooth`（年化 **`10.26%`**，夏普 `0.66`）或纳入 `book_price` 的五因子等权 + 新仓跳空过滤（`交易系统` R23/R24 年化 **`10.52%`**，回撤 **`-20.01%`**），或 10 交易日双周平衡配权 `bw_v15_bal`（2026 OOS **`+7.97%`**）。
2. **精确行业中性席位配额 + 行业内 `score_invvol` 加权 + 5% 单股上限**：
   - 按池内各行业股票占比分配目标 30 席（保证每行业至少 1 席且满足 `ceil(sector_share / 0.05)`），行业预算内按 $\frac{0.5 + \text{score}}{\text{clip}(\text{ivol}, q_{10}, q_{90})}$ 倾斜并迭代封顶 `5%`，将成交后行业偏离从 `43.79%` 压至 `< 1.80%`（[portfolio.py](file:///d:/交易系统1.0/ashare_quant/portfolio.py#L12-L168)）。
3. **双层换手缓冲（留仓席位倍数 + 持仓加分迟滞）**：
   - `交易系统` R22 证明在纯排名留仓下 **`2x` 席位缓冲** 是换手与回撤修复的最优平衡点（年换手 `9.94x → 6.30x`，净年化 `+1.74%`，回撤修复比 `3x` 快 82 个交易日，[CN_ROUND22_RUN.md](file:///d:/交易系统/docs/CN_ROUND22_RUN.md#L16-L37)）；`交易系统1.0` V1.7–V2.0 进一步证明 `holding_bonus = 0.06` 配合 `buffer_mult = 3` 可在中大盘将双边年换手压至 `4.6x ~ 5.2x` 且不伤 Alpha。
4. **仅针对未持仓标的的 20 日隔夜跳空过滤 `entry_gap`**：
   - 指标定义：$\text{GapRisk}_{i,t} = \max_{\tau \in [t-19, t]} \left|\frac{O_{i,\tau}}{\text{PreC}_{i,\tau}} - 1\right|$，每月在同行业内剔除该值最高的 **20%** 股票，但**仅拦截账面未持有的新开仓候选，豁免已有持仓**（避免强行砍仓产生摩擦）。
   - 源码与实证：[r19_risk.py](file:///d:/交易系统/scripts/r19_risk.py#L22-L44)、[r20_plans.py](file:///d:/交易系统/scripts/r20_plans.py#L38-L58)。在 `200-500` 亿档将年化从 `6.31%` 提至 `7.19%`，最大回撤从 `-31.33%` 降至 `-27.45%`，年换手反而从 `6.30x` 降至 `6.06x`（[CN_ROUND20_RUN.md](file:///d:/交易系统/docs/CN_ROUND20_RUN.md#L15-L24)）。
5. **股指期货（IM 中证 1000）60 日滚动 OLS 动态 Beta 对冲 + 风格基差撕裂预警指标**：
   - **动态 Beta 对冲**：80% 股票多头 + 20% 期货保证金现金，月初用过去 60 交易日因果 OLS 估计组合对中证 1000 的 $\hat{\beta}_t \in [0.50, 1.30]$（调仓死区 `beta_deadband = 0.08`），空头名义敞口 $0.80 \times \hat{\beta}_t$。因特质低波选股天然使真实 Beta 低于 1（均值约 `0.74`，名义空头约 `59.4%`），动态对冲在扣除 **6% 年化贴水** 后，`v18_sm_im_b6` / `v20_ortho_sm_im_b6` 实现 **2020–2025 年化 `10.37% ~ 10.42%`、夏普 `1.26`、最大回撤 `-10.65%`、卡玛比 `0.98`**，**通过严格 BY 多重校正（$q = 0.0225$）**，T+3 延迟与 3× 极端摩擦下夏普仍达 `1.13 ~ 1.20`，远优于固定 1:1 对冲（夏普仅 `0.76`）（[hedge.py](file:///d:/交易系统1.0/ashare_quant/hedge.py#L10-L120)、[2026-12-23.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-23.md#L11-L16)）。
   - **风格基差撕裂预警指标（V2.2 回撤解剖提炼）**：实时监控 **60 日滚动相关性 $\text{corr}_{60}(r_{\text{port}}, r_{\text{CSI1000}}) < 0.65$** 与 **实现 $\hat{\beta}_{60} < 0.50$**。2026Q2 `-18.31%` 回撤并非大盘股灾，而是中证 1000 涨 `+5.34%` 时低波池逆势跌 `-17.37%`，相关性从 `0.865` 坍塌至 `0.532`（[2026-12-23.md](file:///d:/交易系统1.0/docs/LOGS/2026-12-23.md#L20-L27)）。
6. **非对称下行半波动率 + 60 日均线趋势门控 `apply_asymmetric_overlay`**：
   - 当滞后指数 $P_{m, t-1} \ge \text{MA}_{60, t-1}$ 时保持 100% 满仓（绝不因牛市高波动暴涨而砍仓）；仅在 $P_{m, t-1} < \text{MA}_{60, t-1}$ 时按 $\min(1, 0.10 / \max(\sigma_{\text{down},20}, \sigma_{\text{down},60}))$ 及带迟滞的回撤阶梯（`-12% → 60%` 恢复线 `-7%`；`-18% → 30%` 恢复线 `-12%`）缩减敞口，将纯多头最大回撤从 `-29.25%` 压至 `-17.80%`（[hedge.py](file:///d:/交易系统1.0/ashare_quant/hedge.py#L123-L235)）。

---

## 三、日内/波段价格行为、微观结构订单流与衍生品有效指标库（`Self-Evolving_Trader` + `交易系统` Crypto 线）

### 3.1 趋势空间底盘、加密时序模板与铁律风控指标

1. **因果 `EMA20` + Wilder `ATR(14)` + 严格已收盘大周期对齐**：
   - `EMA20`：`close.ewm(span=20, adjust=False, min_periods=20).mean()`；`ATR(14)`：Wilder 平滑 `alpha = 1/14`；大周期 `H1` 严格过滤 `close_time <= m15_close_time`（[sim/data.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/data.py#L40-L82)）。
   - 核心判据：`EMA20` 相对 `ATR` 的斜率、收盘位于均线同侧占比、**20 根均线缺口棒（20 Gap Bars，连续 ≥20 根不触均线后的首次回踩顺势机会）**、连续两根收盘越过均线的趋势动摇信号（[02_EMA20用法.txt](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/knowledge/seed/02_EMA20用法.txt#L11-L43)）。
2. **硬性空间门控、盈亏比锁止损与“半仓锁原止损博 TP2”出场机制**：
   - **空间门槛 `MIN_TP1_ATR = 3.0`**：开局支撑阻力区间宽度 $< 3\text{ ATR}$ 直接判铁丝网（Barbwire）`skip` 5–50 根 K 线；下单要求 $|TP_1 - \text{Entry}| \ge 3\text{ ATR}$（[sim/prompt.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/prompt.py#L220-L233)）。
   - **盈亏比锁定 `RR1 ∈ [1.0, 1.5]`**：若 $RR_1 = \frac{|TP_1 - \text{Entry}|}{|\text{Entry} - SL|}$ 越界，**永不改动 `Entry` 和 `TP1`，仅反推调整 `SL`**（防止为了凑高盈亏比而把止损贴现价做成必被扫损的剥头皮单，[sim/rules.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/rules.py#L17-L53)）。
   - **96 局三重障碍体检选优出场法**：触及 `TP1` 平掉 **50% 仓位**，**剩余 50% 仓位永久锁定原始结构止损（严禁移至保本价！）直博 `TP2`**，仅在大周期趋势强劲推进接近 `TP2` 时允许 `modify` 向更远结构延伸 `TP2`（[README.md](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/README.md#L102-L115)、[sim/prompt.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/prompt.py#L298-L320)）。
3. **加密永续合约中高频时间序列模板与组合风控网关（`d:\交易系统\quant\`）**：
   - **多尺度动量 `momentum`**：$0.5 \times \left(\frac{C_t}{C_{t-12\text{h}}} + \frac{C_t}{C_{t-48\text{h}}}\right) - 1$；**波动率调整突破 `breakout`**：$\frac{\ln(C_t / \text{mean}_{24\text{h}}(C_{t-1}))}{\text{std}_{24\text{h}}(\Delta \ln C_{t-1})}$。在 1h UTC 网格滚动 3 个月训练分位点（25%/75% 触发，每 6h 调仓），在趋势周期（如 2024-11）BTC/ETH 双倍成本后夏普达 **`3.02 ~ 4.77`**（[quant/discovery.py](file:///d:/交易系统/quant/discovery.py#L8-L85)）。
   - **允许留现的收缩协方差 Kelly / Mean-Variance 配置 + 实时硬风控网关 `guard()`**：5% 对角收缩协方差下，允许降仓留现的 `kelly`（2025-04 震荡回撤期净收益 `+7.65%`、最大回撤仅 `-2.95%`）与 `mean_variance`（`+5.08%`）显著跑赢满仓等权/风险平价（`-5.56%~-5.85%`）；配合 `quant/risk.py:guard`（**日亏损 ≥2% 当日熔断、峰值回撤 ≥10% 永久停机、单策略上限 25%、相关性 $|\rho| \ge 0.85$ 簇权重上限 40%、年化波动上限 15%、最差 2.5% 小时尾部 CVaR 上限 1%**，[quant/risk.py](file:///d:/交易系统/quant/risk.py#L10-L71)）。

---

### 3.2 动态成交量分布（Dynamic Volume Profile）指标

源码：[d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/profile.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/profile.py#L11-L143) 与 [web/heat.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/web/heat.py#L455-L505)。

1. **自适应价格分箱 `nice_bin` 与 70% 价值区 `[VAL, VAH]`**：
   - 格宽取现价 `0.025%` 规整至 $1/2/5 \times 10^k$（最多 120 行自动粗化），将 1 分钟已收盘 K 线成交量按 `[low, high]` 线性均摊（实时流 `from_trades` 则用约 `1 bp` 逐笔真实成交聚合）；从最大成交量格 **POC** 向两侧贪心并入成交量更大的一侧，直至累计达总成交量的 **70%** 得 `[VAL, VAH]`。
2. **零泄露“冻结价值区”突破确认/拒绝事件（`accept_*` / `reject_*`）**：
   - 为彻底消除“当前突破大阳/大阴线自身改变分箱和价值区边界”的前视污染，专门用突破前独立窗口 `bars[-n-2:-2]`（连 `step` 都取 `bars[-3].close`）计算冻结价值区 `[frozen_val, frozen_vah]`，检验最后三根收盘价 $(C_{-3}, C_{-2}, C_{-1})$（当 $C_{-3} \in [\text{VAL}, \text{VAH}]$ 时）：
     - **`accept_above`**：$C_{-2} > \text{VAH}$ 且 $C_{-1} > \text{VAH}$（真突破站稳价值区上方，叠加 POC/价值区同向 `up` 迁移，强烈支持顺势突破单）；
     - **`reject_above`**：$C_{-2} > \text{VAH}$ 但 $C_{-1} \in [\text{VAL}, \text{VAH}]$（假突破拉回价值区内，触发撤单或震荡上沿反向限价空单）；
     - **`accept_below` / `reject_below`** 对称定义。
3. **ATR 标准化距离与 HVN / LVN 筹码节点（72h 长窗 + 8h 短窗对照）**：
   - `distance_poc_atr = (price - poc) / atr`（及 `vah`、`val` 距离）；
   - **高成交量节点 HVN**：局部极大值且 `vol >= 1.5 * mean_nonzero`（3 ATR 内前 3 个，内部易粘滞震荡）；
   - **低成交量真空带 LVN**：3 ATR 内连续 $\ge 2$ 格满足 `vol <= 0.30 * mean_nonzero`（价格进入真空带推进极快，适合作为 `TP1/TP2` 穿越路径评估）。

---

### 3.3 订单流（Orderflow）与盘口微观结构核心指标

> **防共线铁律**：主动净量 $\Delta$、主动失衡度 `imbalance`、累计量差 `CVD`、最佳报价 `OFI`、永续 `taker_ratio` 同属“主动买卖力量”单一维度，高度共线，决策时**合计只算 1 票**，严禁叠加放大置信度（[03_微观结构与核心因子指南.txt](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/knowledge/seed/03_微观结构与核心因子指南.txt#L8-L10)）。

1. **主动成交失衡 `imbalance`、斜率 `cvd_slope` 与成交推进效率 `efficiency`**：
   - 单根 K 线主动净量 $\Delta_t = 2 \cdot V_{\text{taker\_buy}, t} - V_{\text{total}, t}$（仅在最新连续无缺口时间段累加 $\text{CVD}_t = \sum \Delta_\tau$，任何时间断档立即重置防失真）。
   - 多尺度滚动窗口（`1m / 5m / 15m / 1h / 4h / 1d`，仅统计当前周期整数倍，不插值）：
     $$\text{Imbalance}_W = \frac{\sum_{W}\Delta}{\sum_{W} V}, \quad \text{CVD\_Slope}_W = \frac{\sum_{W}\Delta}{W_{\text{minutes}}}, \quad \text{Efficiency}_W = \frac{C_{\text{last}} - O_{\text{first}}}{\left|\sum_{W}\Delta\right|}$$
   - 源码：[microstructure/tradeflow.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/tradeflow.py#L18-L96)。
2. **三层互补 CVD 背离检测体系**：
   - **第一层（20 根收盘极值背离）**：$C_{-1} > \max(C_{-20:-1})$ 且 $\text{CVD}_{-1} \le \max(\text{CVD}_{-20:-1})$ 为看跌顶背离（底背离对称，[tradeflow.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/tradeflow.py#L43-L50)）。
   - **第二层（40 根含影线扫流动性背离）**：将最近 40 根拆为前 37 根基准段与近 3 根活跃段，若近 3 根最高价 $H_{r\_hi} > H_{p\_hi}$（刺出长上影扫损）而对应 $\text{CVD}_{r\_hi} < \text{CVD}_{p\_hi}$ 且当前 $\text{CVD}_{-1} \le \text{CVD}_{r\_hi}$，捕获经典的 Pin Bar 假突破衰竭（[tradeflow.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/tradeflow.py#L51-L66)）。
   - **第三层（`1.0 ATR` 摆动锚点 + 尾端未确认极值补偿背离）**：用左右 `k=2` 局部极值结合相邻高低点振幅 $\ge 1.0\text{ ATR}$ 过滤杂波提取波段高低点序列，并把尾部最近尚未完成右侧确认但已创极值或拉开 $\ge 1.0\text{ ATR}$ 的最新极值纳入对比（解决传统摆动点滞后 2 根 K 线的痛点），直接标注“最近两高：价更高而 CVD 更低 / 最近两低：价更低而 CVD 更高”（[sim/prompt.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/prompt.py#L72-L157)）。
3. **最佳报价批次 `OFI (1m / 5m)`、五档 `OBI`、点差 `spread_bps` 与深度恢复率 `recovery`**：
   - 严格校验 Binance `depth@100ms` 序列连续性（`pu == lastUpdateId`，交叉盘口或跌出快照边界立即抛 `OutOfSync` 重置，且要求至少预热 60 秒才标 `live`）：
     $$\text{OFI}_k = q_{b,k}\mathbb{I}(b_k \ge b_{k-1}) - q_{b,k-1}\mathbb{I}(b_k \le b_{k-1}) - q_{a,k}\mathbb{I}(a_k \le a_{k-1}) + q_{a,k-1}\mathbb{I}(a_k \ge a_{k-1})$$
     $$\text{OBI} = \frac{D_{\text{bid},5} - D_{\text{ask},5}}{D_{\text{bid},5} + D_{\text{ask},5}}, \quad \text{spread\_bps} = \frac{a - b}{(a + b)/2} \times 10000$$
   - **五档深度恢复率 `bid_recovery / ask_recovery`**：近 60 秒内若五档深度从峰值被砸穿超过 **20%**（$\text{low} \le 0.8 \times \text{peak}$），计算随后补回比例 $\frac{D_{\text{now}} - \text{low}}{\text{peak} - \text{low}}$（[microstructure/orderbook.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/orderbook.py#L73-L104)）。
4. **被动吸收候选事件 `BUY/SELL_ABSORPTION_CANDIDATE`（冰山承接识别利器）**：
   - 冻结前 4 分钟极值作为基准，检验最新 1 分钟逐笔流与盘口同时满足三项条件：
     1. 单边主动成交失衡 `sign * imbalance >= 0.40`（≥40% 强单边主动砸盘或扫货）；
     2. 净价格推进 `progress <= ask - bid`（价格推进不超过 1 个盘口点差，完全推不动）；
     3. 对手盘五档深度恢复率 `recovery >= 0.70`（被吃掉的挂单迅速补回 ≥70%）。
   - 一旦在关键支撑阻力位或价值区边界触发，强烈提示冰山大单被动吸收，严禁顺原方向追单并优先评估撤单（[microstructure/stream.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/stream.py#L19-L42)）。
5. **防晃点（Anti-Spoofing）持续性挂单热力墙与 `±1 ATR` 局部挂单比**：
   - 每 10 秒采集 1000 档深度聚合入分钟桶（自动丢弃最外层截断格防低估），取近 5 分钟均值，仅将挂单量 **$\ge 2.0 \times$ 非零格中位数** 的价位列为候选墙，并回溯过去 40 分钟统计**连续高于 2 倍中位数的持续分钟数 `persist`**（断档 >2 分钟即清零，满 3 分钟才报告持续时长）及较前 5 分钟增减百分比，同时计算现价 `±1 ATR` 内买/卖挂单总量比（[web/heat.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/web/heat.py#L379-L453)）。

---

### 3.4 衍生品、期权波动率背景与 23 维经验卡相似度指标

1. **期权 `ATM IV`、`25-Delta Risk Reversal (RR25)` 与到期时间（严格无外推）**：
   - 取最近 3 个未到期期限，最近平值行权价必须同时具备看涨/看跌双边有效 `markIV` 才输出 `atm_iv`（拒绝用偏离档位顶替）；
   - 在 $|\Delta| \in [0, 1]$ 上严格线性插值（不外推）求 `call_iv25` 与 `put_iv25`，计算偏度：
     $$\text{RR25} = \text{IV}_{25\Delta\text{ Call}} - \text{IV}_{25\Delta\text{ Put}}$$
   - 配合永续合约近 4 个周期持仓量变化率 `oi_change_pct` 与最近结算资金费率 `last_funding_rate`：当 `ATM IV` 偏高且 `oi_change_pct` 激增时判定为高杠杆插针环境，放宽结构空间与止损缓冲；`RR25` 显著偏负代表市场高价抢购下行尾部保护（[microstructure/options.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/microstructure/options.py#L57-L143)、[web/orderflow.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/web/orderflow.py#L46-L80)）。
2. **23 维无量纲经验卡特征与分模块宏平均检索 `card_features.py`**：
   - 从 6 大模块提取纯无量纲特征（不含绝对价格，跨品种/跨时期通用）：`flow`（`imbalance`, `divergence`, `delta_zscore`, `cvd_direction`, `delta_sign`, `cvd_slope_sign`）、`profile`（`location`, `poc_migration`, `value_area_shift`, `event`, 3 个 ATR 距离）、`book`（`obi`, `spread_bps`, `ofi_sign`）、`options`（`atm_iv`, `rr25`, `hours_to_expiry`, `pcr_oi`）、`futures`（`oi_change_pct`, `taker_ratio`, `account_ratio`）、`event`（候选微观事件布尔标记）。
   - 连续特征用截断线性核 $\max(0, 1 - |x - y|/S_k)$（尺度常数：`atm_iv=0.25`, `rr25=0.10`, `hours_to_expiry=168`, `spread_bps=10`, `delta_zscore=3`, `oi_change_pct=5`，其余默认 `1`），离散特征精确匹配；**先在每个模块内部求平均，再跨模块等权宏平均**，避免字段多的模块支配相似度检索（[sim/card_features.py](file:///d:/Self-Evolving_Trader/Self-Evolving_Trader/sim/card_features.py#L6-L60)）。

---

## 四、实证证伪与被淘汰因子/指标避坑清单（`交易系统2.0` 严禁直接复刻）

| 被证伪/淘汰项 | 出处项目与轮次 | 实证失效表现与核心原因 |
| :--- | :--- | :--- |
| **正向高流动性打分 `f_liquidity`**（在已设 1000 万成交额门槛后继续给高成交额加分） | `交易系统` R1/R4 + `交易系统1.0` V1.0 | A 股存在显著非流动性溢价与高换手投机折价：全四档 RankIC 全线为负（`-0.0886 ~ -0.0402`，HAC $t$ 达 `-5.59`），且与特质低波负相关（`-0.335`）。**正确用法：仅作准入门槛（ADV ≥ 1000 万）与单日 0.1%~1% 容量约束，绝不作正向 Alpha 打分。** |
| **财报盈利增长 / 基本面动量 `f_fund_mom`（TTM ROE 同比）** | `交易系统` R6 + `交易系统1.0` V1.0 | 法定披露滞后导致买在业绩增速顶点，遭遇强烈均值回归：`交易系统` R6 加入盈利增长使 `200-500` 亿年化从 `6.31%` 崩塌至 `1.37%`（回撤 `-33.69%`）；`交易系统1.0` `f_fund_mom` IC 为负（`-0.0149`, $t=-2.95$），拖累组合 `-0.437%/月`（$p=0.0021$）。**应改用跨期 ROE 稳定性 `new_roe_stability`。** |
| **月频 RSI 超卖反转（14 日 RSI）** | `交易系统` R18 | **经典的“正 IC 但实盘组合巨亏”陷阱**：`100-200` 亿截面 RankIC 为正（`+0.0334`），但纳入 20% 权重后年化净收益从 `13.52%` 暴跌至 `5.25%`（月净差 `-61.69 bps`, BY $q=0.0433$ 显著恶化），年换手飙升至 `12.06x`，在月频下反复接基本面恶化的飞刀并被摩擦吞噬。 |
| **放量/缩量日内收益剪刀差 `new_smart_vol_spread` 与 Amihud 边际改善 `new_amihud_trend`** | `交易系统1.0` V1.6 + `交易系统` R18 | 传统假说认为“放量涨=主力吸筹”，但 A 股实证完全相反：`new_smart_vol_spread` 原始 IC `-0.0459`（ICIR `-0.798`），7 因子残差 $t = -4.97$；`new_amihud_trend` 残差 $t = -2.12$；R18 涨跌日成交额差 IC `-0.025`。A 股日内放量大涨本质是散户追涨过热，次月显著回吐。 |
| **A 股中短期趋势/路径动量（均线趋势、6-1 月动量、`cand_path_mom`）** | `交易系统` R6/R18 + `交易系统1.0` V1.4 | A 股个股月频截面由均值回归主导：R18 均线趋势 IC 为 `-0.0475 / -0.0431`，`200-500` 亿年化跌至 `2.19%`；`cand_path_mom`（跳过近 10 日的 50 日路径动量）原始 IC `-0.0358`（$t=-3.44$）。 |
| **共线冗余量价因子（`cand_max_ret` MAX 效应、`cand_skew_60`、RSJ 半方差、`new_clv_rev`、60 日低回撤）** | `交易系统` R16/R18 + `交易系统1.0` V1.4/V1.6 | 单独看原始 IC 很高（如 `cand_max_ret` 原始 IC `+0.0848`, $t=9.15$；`new_rsj_asym_vol` 原始 IC `+0.0539`），但与 `f_ivol` / `f_rev_20d` 高度共线（`0.62+`），正交后残差趋近于 0 且推高换手、稀释主因子（R16 加入 `low_max` 使 `100-200` 亿年化从 `13.52%` 跌至 `9.41%`）。 |
| **历史现金股息率因子 `dividend`** | `交易系统` R6 | 表面将 `200-500` 亿年化提至 `8.73%`，但留一年检验发现收益 **100% 依赖 2020 单一年份**（剔除 2020 年后年化差为 `-0.09%`，2026 回撤更深），跨周期稳健性不足。 |
| **对称双边目标波动率风控 `vt15`（15% Vol Targeting）** | `交易系统1.0` V1.2 | A 股高波动状态具有强烈右偏暴涨特征（`high_vol` 状态下多头组合年化高达 `+61.58%~+67.33%`）；机械按总波动率降仓把牛市主升浪一并砍掉，年化从 `14.31%` 暴跌至 `5.14%`（BY $q=0.0484$ 显著负拖累）。**必须改用非对称下行半波动风控或期指动态对冲。** |
| **宽基指数 200 日均线择时 & A 股宽基 ETF（300/500/1000）日频动量/反转/突破择时** | `交易系统` R15 & `ashare_etfs.py` | R15 证实沪深 300 在 200 日均线下方时组合平均日收益反而高于均线上方，均线择时导致深跌底部空仓踏空反转；沪深 300/500/1000 ETF 上的动量、反转、突破策略在 2019–2026 扣费后 **9 组全部跑输买入持有**（年化超额 `-18% ~ -86%` 累计）。 |
| **对已有持仓一刀切执行风险过滤 & 波动扩张/量能不稳过滤** | `交易系统` R19/R20 | 对全仓（含已持仓）执行风险剔除会引发剧烈被动换手与费用激增；波动率扩张 `expansion` 会误杀刚启动的趋势突破股。**风险过滤应仅作用于未持仓的新开仓候选（`entry_*`）。** |
| **极速趋势早期逆势摸顶抄底、静态瞬时挂单大墙、期权 Max Pain 定方向、散户多空比顺追** | `Self-Evolving_Trader` `02/03` 指南 & `options.py` | 极速 Spike 行情早期 CVD 背离与远离 EMA20 常被趋势惯性碾压；瞬时大挂单极易撤单晃点（必须看 ≥5 分钟均值与连续 ≥3~40 分钟持续性 + 70% 深度恢复）；公开期权无做市商净头寸符号（`net_gex = None`），严禁用期权墙/Max Pain 直接赌方向；全市场账户多空比 `account_ratio` 极端值呈反向散户拥挤效应。 |

---

## 五、面向 `交易系统2.0` 的因子与架构融合建议

1. **A 股中低频多因子层（直接继承 `交易系统1.0` V2.0 + `交易系统` R20/R22 精华）**：
   - **底座规范**：沿用 `available_date < signal_date` 严格时点对齐 + `ADV_20 ≥ 1000 万` 硬门槛 + `(date, band, industry)` 百分位秩 + 逐截面 OLS 正交去共线（强制审计全因子 `VIF < 1.5`）。
   - **核心五维正交因子配方**：双核低波 `f_lowvol_blend`（`f_ivol` + `new_parkinson_vol`）+ 跨期盈利稳健度 `new_roe_stability` + 金融修正现金流质量 `f_quality_clean` + 估值锚（中小盘 `f_value_ttm`，200 亿以上大中盘叠加上 `cand_bp`）+ 正交微观抛压 `new_upper_shadow_ortho`。
   - **双周频（10 交易日）快变量增强袖套**：针对中盘（`50-200` 亿）单独设立 10 交易日调仓子策略，接入高 IC 快变量 `cand_overnight_rev`（隔夜减日内）与 `cand_turn_cv`（成交额变异系数稳定性）。
   - **组合执行与风控层**：申万行业精确席位中性 + 行业内 `score_invvol` 加权（单股 ≤5%）+ **仅针对新仓的 20 日最大隔夜跳空过滤 `entry_gap`** + 留仓缓冲（`holding_bonus=0.06` + `2x~3x` 席位缓冲）；对冲端采用 **60 日滚动 OLS 动态 Beta 对冲（0.08 死区）**，并把 **`corr_60(port, index) < 0.65` & `beta_60 < 0.50`** 设为风格基差撕裂降杠杆保护开关。
2. **中高频 / 加密与多品种日内波段层（融合 `Self-Evolving_Trader` 微观引擎 + `交易系统` `quant/risk.py` 硬网关）**：
   - **结构与微观共振开仓**：大周期已收盘 `EMA20` 定向 + 空间门槛 `≥ 3 ATR` + 冻结价值区 `accept_above/below`（突破顺势 `place_stop`）或边界 `reject_above/below` 叠加 `ABSORPTION_CANDIDATE` 与 `1.0 ATR` 波段锚点 CVD 背离（震荡边界反转/撤单），所有主动订单流指标严格合并为 **1 票**。
   - **硬性纪律与组合风控网关**：单笔层面保留 `RR1 ∈ [1.0, 1.5]` 只调 `sl` + **TP1 平半仓、剩半仓锁死原止损博 TP2**；账户组合层面接入 `交易系统` 的 `quant/risk.py:guard`（日亏 2% 熔断、总回撤 10% 停机、高相关簇缩放、尾部 2.5% CVaR ≤1%）与 5% 收缩协方差 Kelly/MV 动态资金分配，并用历史样本对 `Self-Evolving_Trader` 尚未做定量消融的辅助流开关补做严格单步反事实消融验证。
