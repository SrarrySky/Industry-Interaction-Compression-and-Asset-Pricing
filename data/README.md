# 🗃️ Data Directory

> **Public-repository policy:** this directory intentionally contains no market data. Only this README is distributed. All downloaded, licensed, processed, cached, and generated data must remain local and are excluded by `.gitignore`.

This page documents the expected directory layout, table formats, data content, download or preparation routes, and access restrictions used by the experiments. For scientific limitations and interpretation, also see [DATA_AND_LIMITATIONS.md](../docs/DATA_AND_LIMITATIONS.md).

## 📁 Expected local layout

After local preparation, the project may use the following untracked structure:

```text
data/
  README.md                         # the only file distributed publicly
  raw/
    french/                         # downloaded public archives
    tushare/china_2006_2025/        # local Tushare request cache and merged tables
  CRSP/                             # local WRDS exports; never distributed
  authorized/
    us/                             # canonical security-level US input tables
    ashare_2007_2025/               # canonical security-level China input tables
  canonical/                        # processed public US bundle
  separated/                        # processed security-separated US bundle
    ashare_2007_2025/               # processed security-separated China bundle
    ashare_with_bse_2023_2025/      # optional BSE robustness bundle
```

Directory names match the defaults in `configs/`. Alternative locations can be used by changing command arguments and configuration paths consistently.

## 📐 Common format conventions

| Property | Required convention |
|---|---|
| Text encoding | UTF-8 CSV/JSON |
| Missing values | Empty CSV cells or explicit JSON nulls; never undocumented sentinels |
| Daily dates | ISO `YYYY-MM-DD`, parsed as a unique chronological daily index |
| Monthly dates | `YYYY-MM`, parsed as a unique chronological monthly period index |
| Returns | Decimal simple returns; `0.01` means one percent |
| Factors | Decimal factor payoffs; long-short factors are not adjusted by RF again |
| Risk-free rate | Decimal return aligned to the realized month |
| Security IDs | Nonempty strings; do not allow spreadsheet numeric coercion |
| Market capitalization | Positive numeric values in one documented currency and unit system |
| Table order | Chronological within each permanent security identifier |

Rows with duplicate keys, malformed dates, incompatible columns, or nonfinite required values are rejected by the loaders.

## 🌐 Public US data (`data/canonical`)

### Data source

The public route uses the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The project downloader retrieves the declared archives from the provider's official download endpoint.

| Provider archive | Local scientific use |
|---|---|
| `12_Industry_Portfolios_daily_CSV.zip` | Twelve value-weighted daily industry returns |
| `F-F_Research_Data_5_Factors_2x3_CSV.zip` | Monthly market, size, value, profitability, investment, and RF series |
| `F-F_Momentum_Factor_CSV.zip` | Monthly momentum factor |
| `25_Portfolios_5x5_CSV.zip` | Twenty-five monthly size–book-to-market assets |
| `10_Portfolios_Prior_12_2_CSV.zip` | Ten monthly prior-return assets |
| `49_Industry_Portfolios_daily_CSV.zip` | Optional forty-nine-industry route |

### Download and build

From the repository root:

```powershell
python -m src download --config configs/public.yaml
```

The command downloads the archives, selects the declared value-weighted block, converts provider missing codes to missing values, converts percent returns to decimal returns, joins momentum to the monthly factor table, and writes the canonical bundle.

To include the forty-nine-industry input when supported by the command:

```powershell
python -m src download --config configs/public.yaml --include-49
```

### Canonical public files

| File | Index and columns | Content |
|---|---|---|
| `industry_daily.csv` | `date` + 12 industry columns | Value-weighted daily industry simple returns |
| `factors_monthly.csv` | `date`, `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`, `RF`, `MOM` | Monthly factor payoffs and risk-free return |
| `size_bm_monthly.csv` | `date` + 25 portfolio columns | Monthly size–book-to-market portfolio returns |
| `momentum_monthly.csv` | `date` + 10 portfolio columns | Monthly prior-return portfolio returns |
| `industry49_daily.csv` | `date` + 49 industry columns | Optional daily forty-nine-industry returns |
| `manifest.json` | JSON object | Table names, frequencies, shapes, source descriptions, and construction metadata |

`industry_daily.csv` and `industry49_daily.csv` contain total returns. The pricing pipeline aligns monthly RF and forms excess returns exactly once.

## 🏦 Licensed US data (`data/CRSP` and `data/authorized/us`)

The security-separated US route requires user-authorized WRDS exports. These files are not downloaded automatically and must not be redistributed.

### Expected WRDS exports

| Default local file | Required content |
|---|---|
| `data/CRSP/crsp_dsf.csv` | CRSP daily security file with `permno`, `date`, `exchcd`, `shrcd`, `prc`, `ret`, `shrout`, `vol` |
| `data/CRSP/crsp_dsedelist.csv` | Delisting file with `permno`, `dlstcd`, `dlret`, `dlpdt`; `dlstdt` may support event dating |
| `data/CRSP/crsp_name_history.csv` | Name/history file with `permno`, `siccd`, `hsiccd`, `namedt`, `nameenddt` |
| `data/CRSP/crsp_ccmxpf_linktable.csv` | CCM links with `gvkey`, `permno`, `linkdt`, `linkenddt`, `linktype`, `linkprim` |
| `data/CRSP/comp_funda.csv` | Compustat annual fundamentals and actual report date `rdq` |
| `data/CRSP/comp_fundq.csv` | Quarterly report-date support used when annual `rdq` is missing |

The Compustat annual input must include `gvkey`, `datadate`, `rdq`, equity and preferred-stock fields (`seq`, `ceq`, `pstk`, `pstkrv`, `pstkl`, `txdb`, `itcb`) and the operating fields used by the implementation (`revt`, `cogs`, `xsga`, `xint`, `at`, `capx`, `ib`, `ni`, `dp`, `oancf`).

Export these fields using your institution's WRDS access under the applicable provider agreement. Preserve identifier columns as strings where necessary.

### Convert WRDS exports

Inspect the complete interface:

```powershell
python -m src build-wrds --help
```

Example using the default local names:

```powershell
python -m src build-wrds `
  --dsf data/CRSP/crsp_dsf.csv `
  --delist data/CRSP/crsp_dsedelist.csv `
  --name-history data/CRSP/crsp_name_history.csv `
  --funda data/CRSP/comp_funda.csv `
  --fundq data/CRSP/comp_fundq.csv `
  --linktable data/CRSP/crsp_ccmxpf_linktable.csv `
  --output data/authorized/us
```

The conversion produces `stocks.csv`, `classifications.csv`, `disclosures.csv`, and a conversion manifest. Build the security-separated portfolio bundle with the interface in `src/equities/stock_project.py` after choosing and privately storing the donor/test split salt:

```powershell
$env:US_SPLIT_SALT = "<private-predeclared-salt>"
python -m src.equities.stock_project `
  --stocks data/authorized/us/stocks.csv `
  --classifications data/authorized/us/classifications.csv `
  --disclosures data/authorized/us/disclosures.csv `
  --output data/separated `
  --salt $env:US_SPLIT_SALT
```

## 🧾 Canonical security-level schema

### `stocks.csv`

Primary key: `(permanent_id, date)`.

| Column | Type | Meaning |
|---|---|---|
| `permanent_id` | string | Immutable provider security identifier |
| `date` | date | Market-close date |
| `ret` | float | Decimal regular simple return |
| `dlret` | float, nullable | Separate decimal delisting return when applicable |
| `delisted` | boolean | Explicit delisting-event indicator |
| `market_cap` | float | Observed closing capitalization in declared units |
| `exchange_code` | integer | Provider exchange mapping |
| `share_code` | integer | Provider ordinary-share mapping |

The builder combines regular and delisting returns once. A flagged delisting with missing `dlret` follows the explicitly configured missing-data policy; no undocumented penalty is inserted.

### `classifications.csv`

Primary interval key: security plus effective interval.

| Column | Type | Meaning |
|---|---|---|
| `permanent_id` | string | Security identifier |
| `valid_from` | date | Inclusive classification start |
| `valid_to` | date, nullable | Exclusive classification end |
| `published_at` | date | Date on which the label was publicly available |
| `industry` | string | Industry label mapped to the declared common menu |

### `disclosures.csv`

| Column | Type | Meaning |
|---|---|---|
| `permanent_id` | string | Security identifier |
| `fiscal_period_end` | date | Accounting period end |
| `published_at` | date | Actual public release date |
| `book_equity` | float | Positive book equity in units compatible with market capitalization |
| additional fields | numeric, optional | Other declared accounting characteristics |

Only disclosures public by the information date are eligible. Missing public release dates are not replaced by assumed reporting lags.

## 🇨🇳 Tushare A-share data

China data require a Tushare Pro account with permission for every requested endpoint. The token is read from the environment and must not be written to a file.

```powershell
$env:TUSHARE_TOKEN = "<your-token>"
$env:CHINA_SPLIT_SALT = "<private-predeclared-salt>"
```

### Raw tables and fields

| Local table | Required provider fields | Content |
|---|---|---|
| `stock_basic.csv` | `ts_code,name,industry,market,list_date,delist_date,list_status,exchange` | Security status and board identity |
| `trade_cal.csv` | `exchange,cal_date,is_open` | Exchange calendar |
| `daily.csv` | `ts_code,trade_date,close,pre_close,pct_chg` | Daily price observations |
| `adj_factor.csv` | `ts_code,trade_date,adj_factor` | Split/dividend adjustment factor |
| `daily_basic.csv` | `ts_code,trade_date,total_mv` | Total market capitalization |
| `balancesheet.csv` | `ts_code,ann_date,f_ann_date,end_date,report_type,total_hldr_eqy_exc_min_int` | Book equity and actual publication timing |
| `index_member_all.csv` | industry codes/names, `ts_code,in_date,out_date,is_new` | Historical industry membership |
| `shibor.csv` | `date,on,1m` | Local risk-free proxy input |
| `suspend_d.csv` | `ts_code,trade_date,suspend_timing,suspend_type` | Verified full-day suspension records |

### Download and conversion

```powershell
python -m src preflight-china --config configs/china.yaml
python -m src download-china --config configs/china.yaml
python -m src build-china --config configs/china.yaml
python -m src build-china-bundle --config configs/china.yaml
```

The downloader paginates and caches provider responses locally. The conversion uses adjusted prices for total returns, preserves exchange-open missing rows, uses verified suspension records for authorized zero returns, converts Tushare market capitalization to CNY units, and enforces actual disclosure dates.

Expected outputs are:

```text
data/authorized/ashare_2007_2025/
  stocks.csv
  classifications.csv
  disclosures.csv
  china_conversion_manifest.json

data/separated/ashare_2007_2025/
  industry_daily.csv
  factors_monthly.csv
  size_bm_monthly.csv
  momentum_monthly.csv
  donor_monthly.csv
  aggregation_weights_monthly.csv
  donor_market_daily.csv
  test_industry_monthly.csv
  industry_coverage.csv
  separation_manifest.json
  manifest.json
```

## 📦 Processed security-separated bundle

Both US and China separated bundles extend the public bundle format with:

| File | Content |
|---|---|
| `donor_monthly.csv` | Monthly donor-asset returns used for pricing estimation |
| `aggregation_weights_monthly.csv` | Predetermined industry aggregation weights |
| `donor_market_daily.csv` | Daily donor market return |
| `test_industry_monthly.csv` | Held-out industry returns |
| `industry_coverage.csv` | Stock counts and capitalization coverage by industry/date |
| `bm_coverage.csv` | Size–book-to-market portfolio support |
| `momentum_coverage.csv` | Momentum portfolio support |
| `separation_manifest.json` | Donor/test construction and file metadata |
| `manifest.json` | Bundle-level table inventory and data policy |

All monthly tables use the `date` index and decimal returns unless the table is explicitly a weight or coverage table.

## ✅ Local validation

Before starting the registered experiment:

```powershell
python scripts/run_registered.py --output artifacts/paper_run
```

Planning checks for the required bundle manifests and reports missing inputs without launching the expensive analysis. Individual loaders also validate dates, schemas, finite values, expected columns, and chronological order.

## 🔒 What must never be uploaded

- WRDS, CRSP, Compustat, or Tushare source files;
- French archives or processed provider data unless redistribution is allowed;
- API tokens, passwords, private split salts, or environment files;
- local request caches and intermediate conversions;
- processed canonical or security-separated bundles;
- generated experiment outputs derived from restricted data.

The repository `.gitignore` excludes every entry under `data/` except this README. Keep provider data outside source control even when a provider permits personal research use.

## ⚖️ Access and responsibility

Users are responsible for obtaining data lawfully, observing provider terms, and confirming that field definitions and units match the documented contracts. The project cannot supply restricted data or credentials. Reproduction claims must state which route was executed and which inputs were actually available.
