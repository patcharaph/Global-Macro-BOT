# FlowMacro — Global Macro Trading Bot

Personal position trading bot ที่ตรวจจับ macro regime และ allocate ETF โดยอัตโนมัติ

**Strategy V3:** Softmax Regime Probabilities → Blended Allocation → Momentum Filter → Vol Targeting → Weekly Rebalance

**เป้าหมาย:** Beat 60/40 benchmark (SPY 60% + AGG 40%) บน risk-adjusted return ผ่าน paper trading → live IBKR Singapore

---

## How It Works

```
ทุกวันศุกร์ 08:30 (Bangkok)
├── ดึง FRED indicators (yield curve, credit spread, CPI, ฯลฯ)
├── ดึง CFTC COT data (S&P 500, 10Y Treasury, Gold, Crude)
├── ดึง price data (21 tickers + BTC spot)
├── คำนวณ percentile rank (rolling 5 ปีปฏิทิน, flowmacro/regime/scoring.py ตัวเดียวกับ backtest)
├── ตัด indicator ที่ข้อมูลเก่าเกินเกณฑ์ออกจากคะแนน (อีเมลบอกว่าตัวไหน)
├── คำนวณ Growth Score + Inflation Score (0–100)
├── V3: Softmax regime probabilities (4 regimes)
├── V3: Blended allocation = Σ p_k × w_k (ทุก regime พร้อมกัน)
├── Trend overlay ต่อสินทรัพย์ (ตาม config: 13W+26W < −5% ตัดครึ่ง / 10-month SMA / 12-month TSMOM)
├── Vol targeting 10% (ทั้งพอร์ต หรือเฉพาะหุ้น/คริปโต ตาม config)
├── Drawdown control + no-trade band / partial rebalance (ตาม config)
├── ML shadow: ปลดแล้ว 10 ธ.ค. 2026 (ไม่ผ่าน graduation; เปิดใหม่ด้วย FLOWMACRO_ML_SHADOW=true)
├── Portfolio A: อัปเดต paper portfolio $3,000 (rule-based V3)
├── Portfolio B: ปลดพร้อม ML shadow (ดู reports/ml_blend_eval.md)
├── สร้าง AI Macro Thesis (OpenRouter → Claude Sonnet)
└── ส่ง email alert + อัปเดต dashboard
```

### อีเมลรายสัปดาห์ (issue #13)

สร้างจาก `flowmacro/alerts/weekly_email.py` (`render(WeeklyEmailData)`) ส่งข้อความเดียวกันไปทั้งอีเมลและ LINE และเขียนลง `public/weekly_email.txt` (workflow commit ไฟล์นี้ แดชบอร์ดแสดงในหัวข้อ "อีเมลรายสัปดาห์ล่าสุด") ถ้ายาวเกินขีดจำกัดของ LINE จะตัดส่วน technical ท้ายข้อความออกก่อน

```
[FlowMacro] <วันที่> | <REGIME> (p=xx%, up/down Npp from yy%) | สัญญาณ: แรง/กลาง/อ่อน | เปลี่ยนพอร์ต x%
1) ACTION 1 บรรทัด (มุมมองของโมเดล ไม่ใช่คำแนะนำส่วนบุคคล)
2) ความเชื่อมั่น: p ของ regime อันดับ 1 + ระยะห่างจากอันดับ 2 + ระดับ (signal_level ตัวเดียวกับแดชบอร์ด)
3) เปลี่ยนอะไรจากสัปดาห์ก่อน: regime, p, สัดส่วนที่เปลี่ยน ≥ 0.5pp, turnover/ต้นทุน, filter ที่ทำงาน
4) สัดส่วนสุดท้าย (ชุดเดียวกับ paper): ถือสัปดาห์ก่อน / ผลตอบแทน ("ไม่มีข้อมูล" ถ้าไม่มีราคา) / ใหม่ / core-tilt
5) Data as-of: ราคา + ทุก indicator (วันที่ข้อมูล + วันประกาศ), ตัวที่เก่า, Data quality x/15
6) อะไรจะทำให้เปลี่ยนมุมมอง: ระยะของ growth/inflation ถึงเส้น 50
7) ผลงานหลังหักต้นทุน: paper vs 60/40 vs core mix (สัปดาห์/ตั้งแต่เริ่ม), max DD
8) AI thesis: อธิบายสัดส่วนข้อ 4 (ได้รับสัดส่วน, p ทั้ง 4, การเปลี่ยนแปลง, ข้อมูลเก่า, COT) + คำเตือนถ้าขัดกับข้อ 1–2
```
ตัวอย่างอยู่ใน `tests/alerts/snapshots/weekly_email.txt` (snapshot test)

### 4 Regimes

|  | Inflation ต่ำ | Inflation สูง |
|--|---------------|---------------|
| **Growth สูง** | GOLDILOCKS | REFLATION |
| **Growth ต่ำ** | DEFLATION  | STAGFLATION |

**TRANSITIONING** — ไม่ได้ใช้ในการจัดสรรของ V3 (`compute_blended_weights` ตัดออก) ถ้าความน่าจะเป็นเท่ากันทั้ง 4 regime V3 (`v1`) ยังลงทุน 80% ตามค่าเฉลี่ยของ 4 ตะกร้า ไม่ได้ถอยไปตะกร้าป้องกัน ส่วนโครง core + tilt (`v2`) ความไม่แน่นอนทำให้ tilt หายและเพิ่มเงินสด แทนการใช้ป้าย TRANSITIONING

### คะแนนและความน่าจะเป็น (issue #11)

- **ตัวคำนวณคะแนนตัวเดียว:** `flowmacro/regime/scoring.py` ใช้ทั้ง weekly job และ backtest จากข้อมูลเริ่ม 2005 เดียวกัน วันเดียวกันได้คะแนนเท่ากัน (มีเทส)
- **Percentile 5 ปีปฏิทินจริง:** เดิม 5×252 แถวบนข้อมูลรายวันตามปฏิทิน ได้แค่ ≈ 3.45 ปี
- **Indicator ที่ประกาศล่าสุดเก่ากว่า `MAX_AGE_DAYS`:** ไม่นับในคะแนน และอีเมลระบุชื่อ
- **COT:** ใช้ net / open interest เก็บตามวัน as-of (อังคาร) และใช้ตามวันประกาศ (ศุกร์)
- **ชื่อ indicator:** `IPMAN` ชื่อ `industrial_production` (เดิมชื่อ `ism_pmi` แต่ไม่ใช่ PMI) ส่วน ML model เดิมยังรับชื่อเก่าผ่าน alias
- **Calibration:** `scripts/calibrate_regime.py` วัดว่าความน่าจะเป็นที่อีเมลแสดงตรงกับ regime ที่ข้อมูลฉบับแก้ไขยืนยันภายหลังแค่ไหน (Brier, reliability) ผลอยู่ใน `reports/calibration.md` และตาราง p รายสัปดาห์อยู่ใน `reports/regime_probs_weekly.csv`
  - tau 20 มั่นใจน้อยเกินจริง: ที่บอก 40–50% เกิดจริง ~90%
  - tau ที่ calibrate แล้วคือ 3.5 อีเมลแสดงค่านี้แยกเป็นบรรทัด "Calibrated"
  - **ยังไม่ได้ใช้ tau 3.5 กับการจัดสรรของ v1** เพราะใน backtest ทำให้ Sharpe ของ v1 ลดจาก 0.79 เหลือ 0.56
- **Smoothing (`prob_smoothing`, EMA):** เป็น knob ใน config คำนวณจากคะแนนย้อนหลังแบบเดียวกันทั้ง live และ backtest ผล calibration บอกว่าทำให้แย่ลงทุก tau จึงปิดไว้

### V3 Regime Probabilities

```python
# Softmax จาก Euclidean distance ถึง centroids ของแต่ละ regime
prob_k = exp(-d_k / tau) / Σ exp(-d_j / tau)

# Blended allocation — smooth drift แทน hard switch
w_asset = Σ_k (p_k × w_k_asset)
```

---

### Strategic core + tactical tilt (issue #9, config `v2` — shadow)

```python
# core: คงที่ ไม่เปลี่ยนตาม regime (หุ้น / พันธบัตรกลาง-ยาว / ทอง-สินค้าโภคภัณฑ์)
# confidence c = p_top - p_second  (หรือ 1 - entropy)  ∈ [0, 1]
w = core + clip(tilt_scale × c × (Σ_k p_k × basket_k - core), ±7pp/asset, Σ|tilt| ≤ 30pp)
w = w × (1 - low_conf_cash × (1 - c))      # ไม่มั่นใจ → ถือเงินสดมากขึ้น
```

ความน่าจะเป็นเท่ากันทั้ง 4 regime → c = 0 → พอร์ต = core + เงินสดตามกฎ (มีเทส) อีเมลรายสัปดาห์แสดง core vs tilt และ confidence ที่ใช้ `v2` รันแบบ shadow (paper only) คู่กับ `v1` ที่ยังใช้จริง การสลับต้องให้เจ้าของแก้ `configs/strategy/registry.json`

สกุลเงินฐาน: คำนวณทั้งหมดเป็น USD ยังไม่รวมผล USD/THB (ยังเปิดอยู่ใน issue #9)

### ชั้นคุมความเสี่ยง (issue #10, config `v3` — shadow)

ทุกตัวเลือกอยู่ใน `StrategyConfig` (`RISK_GRID`) ค่าเริ่มต้นเท่ากับพฤติกรรมเดิม

| knob | ตัวเลือก |
|---|---|
| `trend_overlay` | `dual` (13W และ 26W < เกณฑ์ → ตัด 50%) · `sma10m` (ต่ำกว่า SMA 43 สัปดาห์ → ออกทั้งหมด, Faber) · `tsmom12m` (ผลตอบแทน 52 สัปดาห์ < 0 → ออก) · `momentum_threshold: null` = ปิด |
| `vol_scope` | `portfolio` (ลดทุกสินทรัพย์) · `risk` (ลดเฉพาะหุ้น/คริปโต) |
| `dd_steps` | เช่น `[[0.10, 0.75], [0.15, 0.5]]` = drawdown จากจุดสูงสุดตลอดอายุของ config ≥10% → ลงทุน 75% |
| `asset_band`, `trade_rate` | ไม่ซื้อขายสินทรัพย์ที่เปลี่ยน < band · เทรดแค่ส่วนหนึ่งของระยะห่างถึงเป้า |

ต้นทุน (0.1% round-trip) หักทั้งใน backtest, paper และ ledger อีเมลแสดง turnover/ต้นทุนรายสัปดาห์ หน้า Strategy Lab แสดง turnover/ปี, ต้นทุน/ปี และ drawdown ปัจจุบันต่อ config

Live execution (IBKR): เพดาน 25% ต่อสินทรัพย์, ไม่ส่งออเดอร์ "Cash", risk guard ใช้ HWM ตลอดอายุและ **fail-closed** (อ่านประวัติไม่ได้ = ไม่เทรด)

## Backtest Results (official, point-in-time)

จาก `scripts/backtest.py` / `scripts/compare_configs.py` (เส้นทางเดียวกับ live, ต้นทุน 0.1% round-trip) ช่วง 2010-01 → 2026-06 holdout ตั้งแต่ 2026-06-12 แยกไว้ ไม่ได้ใช้จูน

| | CAGR | Sharpe | Max DD | turnover/ปี | holdout (26 สัปดาห์) |
|---|---|---|---|---|---|
| `v1` V3 blend (live) | 5.4% | 0.79 | 11.9% | 2.36× | −4.7% |
| `v3` core + tilt + risk layer (shadow) | 3.6% | 0.95 | 5.0% | 0.72× | −1.6% |
| `v4` v3 + calibrated tau 3.5 (shadow) | 4.3% | 0.94 | 5.0% | 0.97× | −2.0% |
| 60/40 SPY/AGG | 9.6% | 0.96 | 21.3% | — | −0.6% |

ตัวเลขหลัง issue #11 (คะแนนแบบใหม่) จาก `reports/compare_v1_v3_v4.md` · `v2` ดู `reports/compare_v1_v2_v3.md` (คะแนนแบบเดิม) · `v3`/`v4` มี Sharpe ใกล้ 60/40 ด้วย drawdown ราว ¼ แต่ CAGR ต่ำกว่ามากเพราะลงทุนน้อยกว่า ทุก config **ยังแพ้ 60/40 ด้าน CAGR** ตัวเลขล่าสุดอยู่ใน `reports/` (ตัวเลข V3 walk-forward เดิม Sharpe 1.06 มาจาก backtest ที่เห็นข้อมูลล่วงหน้า เลิกอ้างแล้ว)

---

## ML A/B Test (Phase 3 Validation)

XGBoost shadow mode — trained on 17 features, NBER-labeled 2000–2024

| Portfolio | Strategy | Capital | Status |
|-----------|----------|---------|--------|
| A | Rule-based V3 (softmax) | $3,000 live tracking | Active since 2026-06-03 |
| B | V3 + XGBoost blend (30% ML / 70% rule) | $3,000 virtual | Active since 2026-06-13 |

ผล 26 สัปดาห์จะประกอบการตัดสิน ML graduation criteria ธ.ค. 2026

---

## Project Structure

```
flowmacro/
├── config.py              # Settings จาก .env
├── data/
│   ├── sources/
│   │   ├── fred.py        # FRED API fetcher
│   │   ├── prices.py      # yfinance fetcher + staleness
│   │   ├── cot.py         # CFTC Legacy COT fetcher
│   │   └── binance.py     # BTC spot price (Binance public API)
│   └── store.py           # Supabase read/write + retry
├── regime/
│   ├── indicators.py      # Indicator registry + percentile rank
│   ├── scorer.py          # Growth/Inflation axis scores
│   ├── classifier.py      # V2B regime + confidence + hysteresis
│   ├── probabilities.py   # V3 softmax probabilities + ML blend
│   └── ml_predictor.py    # XGBoost shadow-mode classifier
├── portfolio/
│   ├── allocator.py       # V3 blended allocation (REGIME_WEIGHTS)
│   ├── momentum_filter.py # Cut assets with negative 13W + 26W momentum
│   ├── vol_targeting.py   # Scale portfolio to 10% annual vol
│   └── rebalance.py       # Rebalance band check + trade list
├── backtest/
│   └── engine.py          # vectorbt wrapper + walk-forward
├── thesis/
│   └── generator.py       # AI macro thesis via OpenRouter
├── broker/
│   ├── base.py            # Abstract BrokerBase
│   └── paper_portfolio.py # Portfolio A (Supabase-backed) + Portfolio B (virtual)
├── alerts/
│   └── gmail.py           # Gmail SMTP alert
├── dashboard/
│   ├── app.py             # Main page: regime + action banner + thesis + weights
│   └── pages/
│       ├── 2_backtest.py       # V3 walk-forward results + V2B legacy expander
│       ├── 3_health.py         # System health + staleness
│       ├── 4_data.py           # Raw data explorer
│       ├── 5_paper_trading.py  # Portfolio A P&L + returns vs benchmark + position P&L
│       └── 6_ab_test.py        # ML A/B Test — Portfolio A vs B equity curves + metrics
└── scheduler/
    ├── daily.py           # Daily price refresh (08:00 Bangkok)
    └── weekly.py          # Friday regime detection + portfolio update (08:30 Bangkok)

scripts/
└── migrate_paper_portfolio_ml.sql   # Supabase schema for Portfolio B table
```

---

## Setup

### Prerequisites
- Python 3.10+
- [FRED API Key](https://fred.stlouisfed.org/docs/api/api_key.html) (ฟรี)
- [Supabase](https://supabase.com) project (free tier)
- Gmail App Password (Google Account → Security → 2-Step Verification → App Passwords)
- [OpenRouter API Key](https://openrouter.ai/keys) (AI thesis)

### 1. Clone + Install

```bash
git clone https://github.com/patcharaph/Global-Macro-BOT.git
cd Global-Macro-BOT
pip install -r requirements.txt
```

### 2. Environment Variables

```bash
cp .env.example .env
# แก้ไข .env ใส่ค่าจริง
```

```env
FRED_API_KEY=your_fred_api_key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=sb_secret_your_service_role_key
GMAIL_SENDER=your@gmail.com
GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
GMAIL_RECIPIENT=your@gmail.com
OPENROUTER_API_KEY=sk-or-your_openrouter_key
```

### 3. Supabase Schema

รัน SQL ใน **Supabase → SQL Editor:**

```sql
-- Time series data (prices + FRED indicators + pipeline outputs)
create table if not exists raw_series (
  id        bigserial primary key,
  series_id text      not null,
  date      date      not null,
  value     float8,
  unique (series_id, date)
);
create index if not exists idx_raw_series_lookup on raw_series (series_id, date);
alter table raw_series disable row level security;

-- Weekly regime history (rule-based)
create table if not exists regime_history (
  id              bigserial primary key,
  run_date        date      not null unique,
  regime          text      not null,
  confidence      float     not null,
  growth_score    float     not null,
  inflation_score float     not null,
  created_at      timestamptz default now()
);
alter table regime_history disable row level security;

-- ML shadow mode regime history
create table if not exists regime_history_ml (
  id              bigserial primary key,
  run_date        date      not null unique,
  ml_regime       text      not null,
  ml_confidence   float     not null,
  rb_regime       text      not null,
  agrees          boolean   not null,
  created_at      timestamptz default now()
);
alter table regime_history_ml disable row level security;

-- AI macro thesis
create table if not exists thesis_runs (
  id              bigserial primary key,
  run_date        date      not null,
  regime          text      not null,
  confidence      float     not null,
  growth_score    float     not null,
  inflation_score float     not null,
  recommendation  text      not null,
  conviction      int       not null,
  reasoning       text      not null,
  risks           text      not null,
  model           text      not null,
  created_at      timestamptz default now()
);
alter table thesis_runs disable row level security;
```

สำหรับ Portfolio B (ML A/B test) รัน `scripts/migrate_paper_portfolio_ml.sql` แยกต่างหาก

### 4. GitHub Secrets (สำหรับ GitHub Actions)

ไปที่ **Settings → Secrets and variables → Actions** แล้วเพิ่ม:

| Secret | Description |
|--------|-------------|
| `FRED_API_KEY` | FRED API key |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_KEY` | Supabase service role key (`sb_secret_...`) |
| `GMAIL_SENDER` | Gmail address สำหรับส่ง alert |
| `GMAIL_APP_PASSWORD` | Gmail App Password (16 chars) |
| `GMAIL_RECIPIENT` | Email ที่รับ alert |
| `OPENROUTER_API_KEY` | OpenRouter key สำหรับ AI thesis |

---

## Usage

### Run Dashboard (Local)

```bash
streamlit run flowmacro/dashboard/app.py
# เปิด http://localhost:8501
```

Dashboard มี 6 pages:
- **Home** — Regime + action banner + signal strength + AI thesis + COT signals + blended weights + returns vs benchmark
- **Backtest** — V3 walk-forward results + V2B legacy expander + equity curves
- **Health** — Data staleness + pipeline run history
- **Data** — Raw data explorer (browse + download any series จาก Supabase)
- **Paper Trading** — Portfolio A P&L, equity curve, weekly log, position P&L, expected returns
- **A/B Test** — Portfolio A (rule-based) vs B (ML-blend 30%) equity curves + Sharpe + MaxDD

### Run Scheduler Manually

```bash
# Weekly job (regime + COT + ML shadow + paper trading + AI thesis + email alert)
python -m flowmacro.scheduler.weekly

# Daily job (price data refresh only)
python -m flowmacro.scheduler.daily
```

### GitHub Actions Schedule

| Workflow | Schedule | Description |
|----------|----------|-------------|
| `daily.yml` | ทุกวัน 08:07 Bangkok (cron `7 1 * * *`) | Refresh prices + derived indicators |
| `weekly.yml` | ทุกศุกร์ 08:07 Bangkok (cron `7 1 * * 5`) | Regime detection + portfolio update + email alert |

Trigger manual run: **Actions → workflow → Run workflow**

**GitHub เริ่มรันช้า (issue #25):** weekly job เคยเริ่มช้า 1–3 ชม. (ส.ค.) จนถึง 12.5 ชม. (4 ธ.ค. 2026) และบางวัน daily job ไม่รันเลย ระบบรับมือดังนี้:
- weekly job ใช้ราคาถึง**ปิดตลาด US รอบล่าสุดที่ปิดแล้ว**เสมอ (`run_timing.last_closed_session`) รันช้าแค่ไหนก็ตัดสินบนราคาปิดวันพฤหัสเหมือน backtest ไม่ใช้ราคาระหว่างวันของวันศุกร์
- เวลาที่ตั้งไว้ เวลาที่เริ่มจริง และความล่าช้า บันทึกใน `public/latest.json` (`run`) และท้ายอีเมล
- cron ตั้งที่นาทีที่ 7 แทน :00 ซึ่งเป็นช่วงที่ GitHub คิวยาวที่สุด
- **weekly มี cron สองเวลา (issue #30)** 08:07 และ 14:07 เวลาไทยทุกวันศุกร์ ถ้า GitHub ทิ้งรอบแรก รอบที่สองจะรันแทน
- **ตัวกันรันซ้ำ:** รอบที่ทำเสร็จจะบันทึกสัปดาห์นั้นไว้ใน `raw_series` (`weekly_run_done`, ใช้วันจันทร์ของสัปดาห์ของราคาปิดที่ใช้ตัดสิน) รอบที่มาทีหลังในสัปดาห์เดียวกันจะจบทันที ไม่ส่งอีเมลหรือ LINE ซ้ำ และไม่อัปเดต paper portfolio ซ้ำ
  - บันทึกหลังส่งอีเมลแล้วเท่านั้น รอบที่ล้มก่อนส่งจึงไม่นับ และรอบถัดไปจะรันใหม่
  - ถ้าอ่าน Supabase ไม่ได้ จะรันต่อไป ยอมให้อีเมลซ้ำดีกว่าพลาดทั้งสัปดาห์
  - ถ้าจะบังคับรันซ้ำ: Actions → Weekly Regime Detection → Run workflow แล้วติ๊ก **force** (หรือตั้ง env `FLOWMACRO_FORCE_WEEKLY=true`)

ถ้ายังช้าเกินรับได้ ให้ใช้บริการภายนอก (เช่น cron-job.org) สั่งรันแทน cron:
`POST https://api.github.com/repos/<owner>/<repo>/actions/workflows/weekly.yml/dispatches` body `{"ref":"main"}`
ใช้ fine-grained token ที่จำกัดแค่ repo นี้และสิทธิ์ **Actions: write** อย่างเดียว ตั้งวันหมดอายุไว้ด้วย
รอบที่สั่งจากภายนอกบันทึกเป็น trigger `workflow_dispatch` และไม่มีค่าความล่าช้า

---

## Indicators

### Growth Axis (50% Tier 1 / 30% Tier 2 / 20% Tier 3)

| Indicator | Source | Tier | Direction |
|-----------|--------|------|-----------|
| Yield curve (10y-2y) | FRED T10Y2Y | 1 | Normal |
| Credit spread (Baa-10y) | FRED BAA10Y | 1 | Inverse |
| Initial Claims | FRED ICSA | 1 | Inverse |
| Industrial Production: Mfg | FRED IPMAN | 2 | Normal |
| Copper/Gold ratio | yfinance HG=F/GC=F | 2 | Normal |
| SPY vs 200MA | yfinance SPY | 2 | Normal |
| COT S&P 500 net speculative | CFTC | 2 | Normal |
| COT 10Y Treasury net speculative | CFTC | 2 | Inverse |
| Unemployment rate | FRED UNRATE | 3 | Inverse |
| Real GDP growth | FRED A191RL1Q225SBEA | 3 | Normal |

### Inflation Axis

| Indicator | Source | Tier | Direction |
|-----------|--------|------|-----------|
| 5Y Breakeven inflation | FRED T5YIE | 1 | Normal |
| DXY trend (UUP 20MA) | yfinance UUP | 2 | Inverse |
| COT Gold net speculative | CFTC | 2 | Normal |
| CPI YoY | FRED CPIAUCSL (derived) | 3 | Normal |
| COT Crude Oil net speculative | CFTC | 3 | Normal |

COT source: [CFTC Legacy Futures-Only](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm) — ออกทุกวันศุกร์ (ข้อมูล ณ วันอังคาร)

---

## Asset Allocation (V3 — Softmax Blended, 20% Cash Buffer)

| Regime | Assets | Weights |
|--------|--------|---------|
| GOLDILOCKS | SPY, QQQ, IWM, EFA, EEM, BTC-USD | 20/16/12/12/13/7% |
| REFLATION | SPY, IWM, EEM, GLD, DBC | 12/8/20/10/30% |
| STAGFLATION | GLD, SLV, DBC, UUP | 34/8/24/14% |
| DEFLATION | TLT, IEF, UUP, SHY | 30/25/15/10% |
| TRANSITIONING (fallback) | SHY, GLD | 25/25% |

Portfolio weights = Σ p_k × w_k_asset (ทุก regime พร้อมกัน ถ่วงน้ำหนักด้วย softmax probs)

---

## Paper Trading (Phase 3 Validation)

เริ่ม 2026-06-03 — Portfolio A + B รันอัตโนมัติทุก Friday:

**Portfolio A (Rule-based V3):**
1. อ่าน V3 blended weights
2. คำนวณ week return จาก actual prices × weights
3. บันทึก `paper_total_value` series → Supabase

> **ปลดแล้ว (10 ธ.ค. 2026):** `scripts/evaluate_ml_blend.py` ให้ผล FAIL: pre-holdout B − A = −0.26%/ปี (t −0.71) ดู `reports/ml_blend_eval.md`

**Portfolio B (ML-blend 30%, virtual):**
1. Blend regime probs: 30% XGBoost + 70% rule-based
2. คำนวณ blended weights จาก ML-adjusted probs
3. บันทึก `paper_portfolio_ml` table → Supabase

**Go-Live criteria** (หลัง 4–8 สัปดาห์ paper trading + ทุน $10k USD):
- [ ] Regime detection รันต่อเนื่อง ≥ 4 สัปดาห์ ไม่มี silent failure
- [ ] Backtest OOS Sharpe ≥ 1.0 (V3: ผ่านแล้ว 1.06)
- [ ] Paper portfolio outperform 60/40 benchmark
- [ ] Dashboard แสดง regime + staleness ถูกต้อง

**ML Graduation criteria** (ธ.ค. 2026 — หลัง 26 สัปดาห์ A/B test):
- [ ] Portfolio B Sharpe > Portfolio A Sharpe
- [ ] ≥ 15/26 สัปดาห์ที่ B outperform A
- [ ] MaxDD B ≤ MaxDD A + 2%

---

## Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.10+ |
| Data — Macro | FRED API (`fredapi`) |
| Data — Prices | yfinance |
| Data — COT | CFTC public ZIP files |
| Data — BTC | Binance public API |
| Storage | Supabase (Postgres + Storage) |
| Backtest | vectorbt (walk-forward) |
| ML | XGBoost (shadow mode, quarterly retrain) |
| Dashboard | Streamlit (space neon theme) |
| Alerts | Gmail SMTP |
| Scheduler | GitHub Actions cron |
| AI Thesis | OpenRouter (Claude Sonnet) |
| Broker (paper) | Custom PaperBroker + Supabase-backed |
| Broker (live) | IBKR Singapore *(Phase 4+)* |

---

## Tests

```bash
pytest  # 143 tests, 0 failures
```

---

## Disclaimer

Personal tool สำหรับใช้ส่วนตัวเท่านั้น ไม่ใช่ investment advice

## Public data snapshot

The daily and weekly jobs write `public/latest.json` (latest recommendation, V3 regime and probability, post-filter weights, and the as-of date, publication date and freshness of every input series). Indicator ages count from publication, the same rule as the regime score. Read it without logging in:

```bash
curl -sS https://raw.githubusercontent.com/patcharaph/Global-Macro-BOT/main/public/latest.json
```

## Backtest (one source of performance numbers)

`python scripts/backtest.py` is the only backtest to quote. It replays the live decision code (`flowmacro.strategy.config.decide`) week by week: decide on Thursday's close, trade at the next US market day's close, 0.1% round-trip (5 bps per side) on turnover, point-in-time data. It reports the pre-holdout period and the holdout from 2026-06-12 (never used for tuning) separately, calendar-year windows, Deflated Sharpe and PBO over the parameter grid, and the 60/40 SPY/AGG benchmark. Output: `reports/backtest_latest.{json,md}` and `reports/backtest_weekly.csv`, which the dashboard reads. `scripts/backtest_v3.py` and `flowmacro/backtest/engine.py` are legacy.
