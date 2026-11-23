# Data access and input schema

## Restricted study data

The empirical analyses use respiratory-surveillance records that the authors are not authorized to redistribute through this code repository. No real surveillance observations are included here. Access conditions and the responsible third-party or institutional request route must be stated in the article's Data Availability statement.

The absence of restricted raw data does not prevent inspection of the complete model implementation. Researchers with authorized data can reproduce the analysis after preparing the two inputs below.

## Weekly pathogen-count input

Default relative path:

```text
processed_data/cities/city_weekly_pathogen_counts.csv
```

Required columns:

| Column | Meaning |
|---|---|
| `city` | City label matching the configured city table |
| `week` | Weekly date parseable by pandas |
| `pathogen` | Pathogen code, for example `IFV` or `RSV` |
| `n_tested` | Number tested in the city-pathogen-week stratum |
| `n_positive` | Number positive in the same stratum |

Only aggregate city-week counts are consumed by the public modelling code. The code does not require patient identifiers.

## Weekly climate inputs

Default directory:

```text
processed_data/climate/
```

One CSV is expected per configured city, named `{province}__{city}_W.csv`. The first column or an `index` column contains the week. Supported climate variables are:

- `temp_c`
- `rh_pct`
- `wdsp_ms`
- `prcp_mm`

## Synthetic demonstration data

`synthetic_demo_data/` is generated from mathematical seasonal functions and pseudorandom draws with a fixed seed. It contains no copied, perturbed, summarized or fitted values from the study data. City and pathogen labels are retained only so the public loader exercises the same interfaces as the analysis scripts.

The synthetic data are suitable for software testing only. They do not support any epidemiological conclusion and cannot reproduce the manuscript's reported effect sizes.
