-- รัน SQL นี้ใน Supabase SQL Editor (supabase.com → project → SQL Editor)

create table if not exists raw_series (
  id        bigserial primary key,
  series_id text      not null,
  date      date      not null,
  value     float8,
  unique (series_id, date)
);

create index if not exists idx_raw_series_lookup
  on raw_series (series_id, date);

create table if not exists backtest_runs (
  id                    bigserial primary key,
  run_id                uuid        not null unique,
  run_date              date        not null default current_date,
  sharpe_ratio          float8,
  max_drawdown          float8,
  annual_return         float8,
  benchmark_sharpe      float8,
  benchmark_return      float8,
  outperforms_benchmark boolean,
  created_at            timestamptz not null default now()
);

create index if not exists idx_backtest_runs_date
  on backtest_runs (run_date desc);

-- Strategy ledger (issue #8): one row per Friday per strategy config version.
-- Row = target weights decided that day + what the previous row's weights
-- earned since then (after turnover cost) + SPY and 60/40 benchmarks.
create table if not exists strategy_weekly (
  id                bigserial   primary key,
  run_date          date        not null,
  config_version    text        not null,
  role              text        not null check (role in ('live', 'shadow')),
  regime            text,
  regime_prob       float8,
  weights           jsonb       not null,
  gross_return      float8,
  cost              float8,
  net_return        float8,
  value             float8      not null,
  bench_spy_return  float8,
  bench_6040_return float8,
  created_at        timestamptz not null default now(),
  unique (run_date, config_version)
);

create index if not exists idx_strategy_weekly_version
  on strategy_weekly (config_version, run_date);
