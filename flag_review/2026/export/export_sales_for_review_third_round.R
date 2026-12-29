# Export a third round of 2026 City triad residential sales for valuations to
# review: eight workbooks of 250 sales each (model-sales-val#194). Sales sent
# in the first two rounds are left out.
#
# Run from flag_review/ so renv activates.
#
# Sales are prioritized the same way as the first two rounds, but with no
# minimum deviation. Too few unsent sales are left above the 1.3 used in those
# rounds to fill the workbooks.
#
# 1. Small-group sales: the sale's statistical group has <= 30 sales, so
#    the model can't flag it as a price outlier, and it has no PTAX outlier
#    flag. They are selected first.
# 2. High/low price deviation sales: the remaining budget, split across
#    townships in proportion to each township's number of unsent sales.
#    Each township fills its share with its largest deviations.

library(DBI)
library(noctua)
library(dplyr)
library(ccao)
library(openxlsx)

# Number of sales in each workbook
WORKBOOK_SIZES <- rep(250, 8)
MAX_SALES <- sum(WORKBOOK_SIZES)

# Matches classify_outliers() in src/utils.py, which suppresses price
# outlier flags when the group has <= min_groups_threshold sales
SMALL_GROUP_MAX_SIZE <- 30

# Upper limit on small-group sales, so they can't crowd out the high/low
# group
SMALL_GROUP_MAX_SALES <- 300

# The workbooks sent in the first two rounds
SENT_PATHS <- file.path(
  "2026/temp_exported_workbooks",
  c(
    "city_2026_sales_for_review_12_08_2026.xlsx",
    sprintf("city_2026_sales_for_review_second_export_%d.xlsx", 1:4)
  )
)
OUTPUT_PATHS <- sprintf(
  "2026/export/city_2026_sales_for_review_third_export_%d.xlsx",
  seq_along(WORKBOOK_SIZES)
)

# Sales already sent for review in the first two rounds
sent_doc_nos <- SENT_PATHS %>%
  lapply(\(path) pull(read.xlsx(path, sep.names = " "), `Sale Doc No`)) %>%
  unlist()
stopifnot(length(sent_doc_nos) > 0, !anyNA(sent_doc_nos))

AWS_ATHENA_CONN_NOCTUA <- dbConnect(
  noctua::athena(),
  rstudio_conn_tab = FALSE
)

# Same query as the first two rounds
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

# If many sent sales are missing here, doc numbers may have changed since the
# earlier rounds and the exclusion below can't be trusted
message(
  sum(sent_doc_nos %in% df_flags$doc_no), " of ", length(sent_doc_nos),
  " sent sales found in the current data"
)

# Rank every unsent sale once. Ties break on doc_no, so a re-run on the same
# data puts every sale in the same workbook
df_ranked <- df_flags %>%
  filter(!doc_no %in% sent_doc_nos) %>%
  mutate(
    largest_deviation = if_else(
      coalesce(abs(sv_price_per_sqft_deviation), 0) >
        coalesce(abs(sv_price_deviation), 0),
      sv_price_per_sqft_deviation,
      sv_price_deviation
    ),
    sort_key = abs(largest_deviation)
  ) %>%
  filter(!is.na(sort_key)) %>%
  arrange(desc(sort_key), doc_no) %>%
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

high_low_pool <- df_ranked %>%
  anti_join(small_group, by = "doc_no")

high_low_budget <- MAX_SALES - nrow(small_group)

# Round each township's share up, then trim the smallest deviations, so the
# workbooks come out at exactly the requested sizes
high_low <- high_low_pool %>%
  filter(
    row_number() <= ceiling(n() * high_low_budget / nrow(high_low_pool)),
    .by = township_code
  ) %>%
  slice_head(n = high_low_budget)

# Deal the ranked sales out in proportion to workbook size, so every workbook
# gets a similar mix and is sorted from largest to smallest deviation
selected <- bind_rows(
  small_group %>% mutate(selection = "Small group"),
  high_low %>%
    mutate(
      selection = if_else(
        largest_deviation > 0, "High deviation", "Low deviation"
      )
    )
) %>%
  arrange(desc(sort_key), doc_no) %>%
  mutate(
    workbook = rep_len(
      rep(seq_along(WORKBOOK_SIZES), WORKBOOK_SIZES / min(WORKBOOK_SIZES)),
      n()
    )
  )

stopifnot(
  tabulate(selected$workbook, length(WORKBOOK_SIZES)) == WORKBOOK_SIZES,
  !anyDuplicated(selected$doc_no),
  !selected$doc_no %in% sent_doc_nos
)

print(count(selected, selection))
print(count(selected, township = ccao::town_convert(township_code), selection))
print(count(selected, workbook, selection))

# With no minimum deviation, this shows how far down the ranking the export
# had to reach
message("Smallest deviation selected: ", round(min(selected$sort_key), 2))

# - - - - - - - - - - -
# Write the workbooks
# - - - - - - - - - - -

write_workbook <- function(sales, path) {
  output <- sales %>%
    transmute(
      PIN = pin,
      `Sale Doc No` = doc_no,
      Address = address,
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
  addStyle(
    wb, "Sheet1",
    createStyle(numFmt = "$#,##0"),
    rows = 2:(nrow(output) + 1),
    cols = which(names(output) == "Sale Price")
  )
  # Set widths by hand, since "auto" leaves dates too narrow (shown as ####) and
  # doesn't leave room for bold headers and filter arrows
  widths <- pmax(
    nchar(names(output)) + 5,
    sapply(output, \(col) max(nchar(as.character(col)), 0, na.rm = TRUE)) + 3
  )
  widths[names(output) == "Notes"] <- 40
  setColWidths(wb, "Sheet1", cols = seq_along(output), widths = widths)
  saveWorkbook(wb, path, overwrite = TRUE)
}

for (i in seq_along(WORKBOOK_SIZES)) {
  write_workbook(filter(selected, workbook == i), OUTPUT_PATHS[i])
}
