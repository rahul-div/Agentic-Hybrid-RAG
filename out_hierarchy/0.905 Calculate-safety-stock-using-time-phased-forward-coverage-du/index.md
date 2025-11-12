## 0.905 Calculate safety stock using time-phased forward coverage durations

When the system calculates safety stock for a SKU that is using a safety stock rule with a forward coverage component (a SKU whose SKUSafetyStockParam:SSRule is 2, 3, 4, 6, 7, or 8), it reviews SKUSafetyStockParam:SSTemplate. If the SKU is assigned to a template, the system finds the rows in the SSTemplateData table that apply to the specified template. Using the Effective Date specified in SSTemplateData:Eff, it determines the appropriate row for the date being planned, then adds the number of days of forward coverage specified in that row (in SSTemplateData:IncCovDur) to the number of days of forward coverage in SKUSafetyStockParam:SSCov. This is the total number of days of forward coverage, or the forward coverage duration.

For any periods that fall outside of those specified in SSTemplateData:Eff, the system uses a value of zero both for the base forward coverage (in SKUSafetyStockParam:SSCov) and the incremental forward coverage (SSTemplateData:IncCovDur).

Using total demand (safety stock Rules 3 and 4), adjusted demand (safety stock Rules 2 and 6), or total independent demand (Rules 7 and 8), the system totals the units of demand within the forward coverage duration. For Rules 1, 2, 3, 6, and 7, this number is the safety stock (SKU projection SS) as of SKU projection Date. For Rules 4, 5, and 8, this number is added to the calculated statistical safety stock value in the StatSS table. The result is placed in SKU projection SS.
## 

Weeks

25

20

15

