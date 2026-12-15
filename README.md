# Irrigation gives higher yields through cooler fields — code and data

Code and data for Berendes, Grassini & Huybers, *Irrigation gives higher yields
through cooler fields* (submitted to *Nature Water*).

The analysis measures the land surface temperature (LST) of irrigated and
non-irrigated maize and soybean fields in Nebraska with 30-m Landsat
observations and probabilistic irrigation maps, and relates these temperatures
to county yields reported by irrigation status and to field-level records of
metered irrigation and yield.

## Repository layout

```
gee/        Google Earth Engine scripts (LST exports at 30 m and 1 km, soybean map export, Fig. 1 map)
analysis/   paper_figures.ipynb: all analyses, figures and tables (paper_figures.py is the same code as a script)
data/       Input data (layout below); the largest files are archived at Zenodo
figures/    Output folder (created when the notebook runs)
```

## Data

Included in `data/` in this repository:

| Path in `data/` | Contents | Source |
|---|---|---|
| `exports/LST_csb_hist_maize.zip`, `exports/LST_csb_hist_soy.zip` | Joint histograms of field land surface temperature (LST) and irrigation probability for every county and Landsat scene, July–August 2003–2023, from 30-m Landsat LST averaged within Crop Sequence Boundaries fields (unzipped automatically by the notebook) | `gee/gee_csb_field_hist_export.js` |
| `exports/LST_csb_hist_maize_1km.zip` | The same for maize, 2003–2018, with Landsat LST aggregated to 1 km before field extraction | `gee/Export3_CSB_1km.js` |
| `GEE_exports/` | NASS county yields of irrigated and non-irrigated maize and soybean | USDA NASS Quick Stats |
| `results/ghcn_ne_julaug_2003_2015.csv` | Daily maximum air temperature at GHCN-Daily stations in Nebraska | NOAA GHCN-Daily |
| `images/` | Image panels for Fig. 1 | Earth Engine |
| `nrd_aggregates/` | Aggregated summaries of the NRD field records (see below) | Nebraska NRDs, aggregated |

Too large for GitHub and available from the authors on request (to be archived
at Zenodo): county LST histograms by irrigation probability
(`exports/LST_county_hist*`, about 0.7 GB), field irrigation probabilities by
county and year (`exports/LST_field_p*`, about 0.9 GB), MODIS LST of irrigated
and non-irrigated maize by county and scene (`modis/`, about 2 GB) and the
statewide map layers for Fig. 1 (`GEE_statewide/`). The main results (cooling
statistics, yield response, Table 1 and the 30-m/1-km comparison) are computed
from the field histograms and yields in this repository; the section "County
pipeline", Fig. 1 and the MODIS comparison also need the larger files.

The annual 30-m irrigation probability maps for maize and soybean (2003–2023)
are archived on HydroShare:
http://www.hydroshare.org/resource/214a74d3d1694cc29c07f2d3da14a2b2.
To rerun the Earth Engine scripts, upload the maps as Earth Engine image assets
and change the asset folder at the top of each script.

**Field records.** The Nebraska Natural Resources District (NRD) field-level
records of irrigation and yield contain landowner-identifiable information and
were provided under data-sharing agreements that prohibit public distribution.
The individual records are not included; requests should be directed to the
relevant NRDs. Aggregated summaries are provided in `data/nrd_aggregates/`, for
maize and soybean, 2003–2015. No table contains field identifiers, coordinates
or individual field-years, and any row or bin with fewer than 10 field-years is
left out:

| File | Contents |
|---|---|
| `nrd_<crop>_group_year.csv` | One row per NRD, year and irrigation group (dryland; 2–6, 6–10 and ≥ 10 inches applied): number of field-years, mean and SD of yield and log yield, mean water applied, mean degree days below and above the breakpoint (36.5 °C maize, 35 °C soybean), mean days per season at or above 38 and 40 °C |
| `nrd_<crop>_group.csv` | The same, one row per irrigation group (all NRDs and years) |
| `nrd_<crop>_lst_hist.csv` | Histogram of field-scene land surface temperature (1 °C bins) for each irrigation group |
| `nrd_<crop>_cooling_hist.csv` | Histogram of local cooling (field LST minus mean LST of dryland fields within 5 km, 0.25 °C bins) for each irrigated group, for all days and for the coolest, middle and hottest third of days by station maximum air temperature |

The notebook detects whether the individual records are present (`HAS_NRD`).
Without them, the cells marked "needs NRD field records" do not run, and the
fitted field-record responses (Fig. 3c,d) and the field-record rows of Table 1
cannot be refitted; the aggregated tables reproduce the exposure statistics, the
temperature strips in Fig. 3c,d and Supplementary Figs. S4 and S5.

## Running the code

```
pip install -r requirements.txt
cd analysis
jupyter notebook paper_figures.ipynb
```

By default the notebook reads `../data` and writes to `../figures`; set the
environment variables `LST_YIELD_DATA` and `LST_YIELD_OUT` to change this. Run
the cells in order. Some cells write earlier versions of figures that are not in
the paper; the notes above each cell say which outputs are used.

| Paper item | Notebook section |
|---|---|
| Fig. 1 (`Fig1_statewide`), Fig. 2 (`Fig2_landsat_vs_modis`), Extended Data Fig. 1 | Figs. 1 and 2, Extended Data Fig. 1 |
| Fig. 3 (`Fig2_field_2x2_perday`) | Yield response figure |
| Table 1 | Fraction of the high-temperature loss avoided; Sensitivity of the fraction avoided; Field records: loss avoided |
| Extended Data Fig. 2 (`ED_days_in_buckets`) | Days per season in temperature classes |
| Extended Data Fig. 3 (`ED_uncertainty_piecewise`) | Final piecewise-linear fits |
| Extended Data Fig. 4 (`ED_east_west_piecewise`) | Western and eastern Nebraska |
| Supplementary Fig. S1 (`SI1_county_yields`) | Earlier figure set and supplementary figures |
| Supplementary Fig. S3 (`SI_Fig2_spline_perday`) | Yield response with smoothing splines |
| Supplementary Figs. S4, S5 (local cooling in the field records) | Earlier figure set and supplementary figures |
| Sensitivity to spatial resolution (30 m against 1 km) | Sensitivity to spatial resolution: losses; cooling |

## Citation

Please cite the paper and the companion irrigation-map paper:
Berendes, G. F., Grassini, P. & Huybers, P. J. Probabilistic estimates of irrigation
using land surface temperature. ESS Open Archive (2026). doi:10.22541/essoar.15005329/v1

## License

Code: MIT License. Data: CC BY 4.0.
