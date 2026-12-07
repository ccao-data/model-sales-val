# Export 2026 City triad residential sales for valuations to review.
#
# Run from flag_review/ so renv activates. Writes a single workbook with
# at most MAX_SALES rows, drawn from two groups:
#
# 1. Small-group sales: the sale's statistical group has <= 30 sales, so
#    the model can't flag it as a price outlier, and it has no PTAX outlier
#    flag. These sales go straight into the training data unreviewed.
#    They are selected first.
# 2. High/low price deviation sales: the remaining budget, split across
#    townships in proportion to each township's number of qualifying
#    sales. Each township fills its share with its largest deviations.
#
# Both groups rank sales the same way as the 2025 export: the larger of
# abs(sv_price_deviation) and abs(sv_price_per_sqft_deviation).
#
# Sales already loaded into sale.flag_review are not dropped on purpose,
# to check whether the flag_review uniqueness tests catch them.

library(DBI)
library(noctua)
library(dplyr)
library(ccao)
library(openxlsx)

MAX_SALES <- 1000

# Minimum deviation (in SDs) for either group. Lower than the model's 2.0
# SD bound because a small group can't produce large deviations: with n
# sales the largest possible deviation is (n - 1) / sqrt(n) SDs, about
# 1.15 for n = 3 and 1.5 for n = 4. A 2.0 cutoff would hide most of them.
MIN_DEVIATION <- 1.3

# Matches classify_outliers() in src/utils.py, which suppresses price
# outlier flags when the group has <= min_groups_threshold sales
SMALL_GROUP_MAX_SIZE <- 30

# Upper limit on small-group sales, so they can't crowd out the high/low
# group
SMALL_GROUP_MAX_SALES <- 300

OUTPUT_PATH <- "2026/export/city_2026_sales_for_review.xlsx"

AWS_ATHENA_CONN_NOCTUA <- dbConnect(
  noctua::athena(),
  rstudio_conn_tab = FALSE
)

# Same universe as the 2025 export (vw_pin_sale joined to the flag that
# vw_pin_sale points to, triad from vw_pin_universe), with these changes:
# - sv_run_id was renamed to flag_run_id (data-architecture#977), and the
#   join now also matches on flag version
# - sale.group_mean is joined to get the size of the sale's group
# - condos are all of 297/299/399, not just 299
df_flags <- dbGetQuery(
  conn = AWS_ATHENA_CONN_NOCTUA,
  "
  SELECT
    vw_ps.pin,
    vw_ps.doc_no,
    vw_ps.class,
    vw_ps.township_code,
    vw_ps.sale_price,
    vw_ps.sale_date,
    flag.sv_is_outlier,
    flag.sv_is_ptax_outlier,
    flag.sv_outlier_reason1,
    flag.sv_outlier_reason2,
    flag.sv_price_deviation,
    flag.sv_price_per_sqft_deviation,
    gm.group_size,
    vw_pa.prop_address_full || ', ' || vw_pa.prop_address_city_name AS address,
    EXISTS (
        SELECT 1
        FROM default.vw_pin_permit vw_pp
        WHERE vw_pp.pin = vw_ps.pin
          AND vw_pp.assessable = 'A'
          AND CAST(vw_pp.year AS integer)
                BETWEEN CAST(vw_ps.year AS integer) - 2
                    AND CAST(vw_ps.year AS integer)
    ) AS has_recent_assessable_permit
  FROM default.vw_pin_sale AS vw_ps
  INNER JOIN sale.flag AS flag
    ON vw_ps.doc_no = flag.meta_sale_document_num
    AND vw_ps.flag_run_id = flag.run_id
    AND vw_ps.flag_version = flag.version
  LEFT JOIN sale.group_mean AS gm
    ON flag.\"group\" = gm.\"group\"
    AND flag.run_id = gm.run_id
  LEFT JOIN default.vw_pin_universe vw_pu
    ON vw_ps.year = vw_pu.year
    AND vw_ps.pin = vw_pu.pin
  LEFT JOIN default.vw_pin_address vw_pa
    ON vw_ps.year = vw_pa.year
    AND vw_ps.pin = vw_pa.pin
  WHERE vw_pu.triad_name = 'City'
    AND vw_ps.year = '2026'
    AND vw_ps.class NOT IN ('297', '299', '399')
  "
)

# Rank every sale once. Multi-PIN sales appear once per PIN, so keep one
# row per doc_no, as the 2025 export did.
df_ranked <- df_flags %>%
  mutate(
    sort_key = pmax(
      abs(sv_price_deviation),
      abs(sv_price_per_sqft_deviation),
      na.rm = TRUE
    )
  ) %>%
  filter(!is.na(sort_key), sort_key >= MIN_DEVIATION) %>%
  arrange(desc(sort_key)) %>%
  distinct(doc_no, .keep_all = TRUE)

# - - - - - - - - - - -
# Group 1: small-group sales the model can't flag
# - - - - - - - - - - -

small_group <- df_ranked %>%
  filter(
    group_size <= SMALL_GROUP_MAX_SIZE,
    !sv_is_outlier,
    !sv_is_ptax_outlier
  ) %>%
  slice_head(n = SMALL_GROUP_MAX_SALES)

# - - - - - - - - - - -
# Group 2: high/low price deviation, split across townships
# - - - - - - - - - - -

# Each township gets a sample in proportion to its
# number of sales
high_low_budget <- MAX_SALES - nrow(small_group)

high_low_pool <- df_ranked %>%
  filter(!(doc_no %in% small_group$doc_no))

township_quotas <- high_low_pool %>%
  count(township_code, name = "n_available") %>%
  mutate(
    share = pmin(
      n_available,
      high_low_budget * n_available / sum(n_available)
    ),
    n_selected = floor(share) + (
      row_number(desc(share - floor(share))) <=
        min(high_low_budget, sum(n_available)) - sum(floor(share))
    )
  )

high_low <- high_low_pool %>%
  inner_join(
    select(township_quotas, township_code, n_selected),
    by = "township_code"
  ) %>%
  group_by(township_code) %>%
  filter(row_number(desc(sort_key)) <= n_selected) %>%
  ungroup() %>%
  select(-n_selected)

selected <- bind_rows(
  small_group %>% mutate(selection = "Small group"),
  high_low %>% mutate(selection = "High/low deviation")
) %>%
  arrange(desc(sort_key))

stopifnot(
  nrow(selected) <= MAX_SALES,
  !anyDuplicated(selected$doc_no)
)

# Summary for the console. The selection column isn't in the workbook.
print(count(selected, selection))
print(count(selected, township = ccao::town_convert(township_code), selection))

# - - - - - - - - - - -
# Write the workbook
# - - - - - - - - - - -

output <- selected %>%
  transmute(
    PIN = pin,
    `Sale Doc No` = doc_no,
    Address = address,
    `CCRD Link` = "",
    `Township Name` = ccao::town_convert(township_code),
    `Sale Price` = as.numeric(sale_price),
    `Sale Date` = as.Date(sale_date),
    `Has Recent Assessable Permit` = has_recent_assessable_permit,
    `Outlier Reason 1` = sv_outlier_reason1,
    `Outlier Reason 2` = sv_outlier_reason2,
    `Sale is Arm’s Length` = "",
    `Characteristic Change` = "",
    `Field Check` = "",
    `Class Change` = "",
    Notes = "",
    `Work Drawer` = "",
    FLIP = ""
  )

wb <- createWorkbook()
addWorksheet(wb, "Sheet1")
writeData(
  wb, "Sheet1", output,
  withFilter = TRUE,
  headerStyle = createStyle(textDecoration = "bold")
)

# Link each PIN to its page on the Cook County Clerk's recordings site
link_col <- which(names(output) == "CCRD Link")
writeFormula(
  wb, "Sheet1",
  paste0(
    'HYPERLINK("https://crs.cookcountyclerkil.gov/Search/ResultByPin?id1=',
    output$PIN, '", "CCRD Link")'
  ),
  startCol = link_col,
  startRow = 2
)
addStyle(
  wb, "Sheet1",
  createStyle(fontColour = "#0563C1", textDecoration = "underline"),
  rows = 2:(nrow(output) + 1),
  cols = link_col
)

addStyle(
  wb, "Sheet1",
  createStyle(numFmt = "$#,##0"),
  rows = 2:(nrow(output) + 1),
  cols = which(names(output) == "Sale Price")
)
setColWidths(wb, "Sheet1", cols = seq_along(output), widths = "auto")
saveWorkbook(wb, OUTPUT_PATH, overwrite = TRUE)
