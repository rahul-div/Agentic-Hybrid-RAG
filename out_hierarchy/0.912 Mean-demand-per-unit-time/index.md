## 0.912 Mean demand per unit time

The mean demand per unit time affects the variance of demand over the replenishment lead time calculation only when there is uncertainty in supply capability (in other words, when the value you set in SKUSafetyStockParam:LeadTimeSD is greater than zero).

Either the system can estimate the mean demand per unit time, or you can specify it as an input. Depending on certain characteristics of your business for the SKU under consideration (such as, whether seasonality is a factor), you must calculate either a time-variant or time-invariant mean demand per unit time.

If you have specified the name of a valid Cal:Type 3 (Reporting) calendar in the SKUSafetyStockParam:AvgDmdCal column and populated the corresponding CalData table appropriately, time-phased values of the mean demand per unit time are calculated by the Statistical Safety Stock process (with the Average Demand option selected) according to the time buckets specified by this calendar. Starting from OHPost, the system constructs time buckets according to data specified in CalData.

If you have not specified a valid Type 3 calendar in SKUSafetyStockParam:AvgDmdCal, the system does not calculate time-phased values for mean demand per unit time. Instead, it uses a single value for the entire planning horizon.

To calculate mean demand per unit time, the system uses the following tables and columns:

- l AvgDmd table
- l SKUSafetyStockParam:AvgDmdCal
- l SKUSafetyStockParam:AvgDmdLookBwdDur
- l SKUSafetyStockParam:AvgDmdLookBwdDur

The logical flow for the calculation of mean demand per unit time is as follows. The system:

1. Verifies if you have selected Average Demand on the Statistical Safety Stock process page. This logic applies only if you have selected this option.
2. Reads the SKUs selected in the data search associated with this process and runs the following steps for each SKU.
3. Reads the value in SKUSafetyStockParam:AvgDmdCal.
4. l If a valid calendar (Type 3) indicates that mean demand per unit time must be calculated in a time-phased manner according to the values specified in the CalData rows corresponding to the name of the calendar in AvgDmdCal. Go to Step 4.
5. l If no value is specified in AvgDmdCal, the system calculates a constant mean demand per unit time for the entire planning horizon. Go to Step 7.
4. Starting from OHPost, constructs the time buckets according to the values specified in the CalData rows that correspond to the calendar in AvgDmdCal. Each bucket has a valid start time and end time. The buckets are consecutive, with the start time of the first bucket occurring at OHPost, and the last bucket is the latest bucket whose start time falls before the end of the planning horizon.
5. For each time bucket (from first to last), performs the following steps:
- a. Sums the history or the total demand (whichever is appropriate) according to the value specified in AvgDmdLookBwdDur from the start time of this bucket.
- b. To the resulting sum, adds the total demand that falls within this bucket.
- c. To the resulting sum, adds the total demand that falls within the duration defined by: end time of this bucket + AvgDmdLookFwdDur.
- d. Divides the sum obtained by the total number of minutes in the duration defined by [start time of this bucket - AvgDmdLookBwdDur, MIN (end time of this bucket + AvgDmdLookFwdDur, end of the planning horizon)]. This calculation gives the mean demand per unit time for each time bucket.
- e. For the next bucket, repeats Step 5. Continues to repeat until the last bucket is processed.
13. The process uses TotDmd for calculation of AvgDmd where MSE rule = 4. TotFcst is used for other MSE Rules.
6. Populates the AvgDmd table with the estimated average replenishment quantities. If the SKU is time-variant, the system populates multiple rows of the table. If the SKU is time-invariant, the system populates only one row.

