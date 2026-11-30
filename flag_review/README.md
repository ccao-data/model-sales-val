# Flag review

Valuations analysts review a selection of sales by hand each year. We export
workbooks of sales for them to fill in, and their answers are loaded into the
`sale.flag_review` table in Athena. `sale.vw_outlier` combines that table with
the flags from the sales validation model.

Each review year gets its own subfolder (e.g. `2025/`), with `export/` for the
scripts that build the workbooks and `review_analysis/` for analysis of the
returned results. All years share the renv environment in this folder.
