## 0.974 The following steps are involved:

1. The template is created in the SSTemplate table in the format ItemId@LocationId\_ Planname .
2. The calculated safety stock coverage duration is published to the SSTemplateData: IncCovDur column, for each time period (Eff), under each template.
3. o If UseAdjustedCov = false then safety stock duration is calculated as follows: SafetyStock/MeanDailyDmd
4. o If UseAdjustedCov = true , then the safety stock coverage duration is calculated based on the Adjusted Coverage logic.
3. Templates created in the SSTemplate table for each SKU are inserted into the SKUSafetyStockParam: SSTemplate column against the corresponding SKUs.
4. The SKUSafetyStockParam: SSCov column is updated to 0 for the SKU specified in the previous step.
7. l Non Time Effective Safety Stock as Coverage Duration : If selected, this process publishes the first approved time bucket safety stock as coverage duration to the SKUSafetyStockParam: SSCov column.
8. o If UseAdjustedCov = false , then SSCov is calculated as follows: SafetyStock/MeanDailyDmd
9. o If UseAdjustedCov = true , then the safety stock coverage duration is computed based on the Adjusted Coverage Calculate Target Safety Stock process.

