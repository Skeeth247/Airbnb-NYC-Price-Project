# Raw data source notes

Download the detailed NYC listings file for the 14 September 2026 snapshot from Inside Airbnb's [Get the Data page](https://insideairbnb.com/get-the-data/).

When the file is downloaded, record:

- exact file name and source URL;
- snapshot date shown by Inside Airbnb;
- date downloaded and by whom;
- file size and, ideally, SHA-256 checksum;
- any discrepancy between the page's listed snapshot and the file contents.

Do not commit raw data unless the course team explicitly requires it. The repository ignores files in this folder.

## Census files (`data/raw/census/`)

- ACS 5-year 2020-2024 table-based summary files B19013, B25064, B01003:
  https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/
- TIGER/Line 2024 census tracts, New York State:
  https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_36_tract.zip
- Downloaded 9 December 2026. `nyc_tract_acs2024.csv` and `nyc_tracts_2024.gpkg` are
  NYC-only extracts (2,327 tracts) built from these files by `airbnb_price.census`.
