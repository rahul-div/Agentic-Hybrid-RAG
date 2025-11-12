## 0.934 MAP and LPOpt

The LPOpt and MAP solvers calculate the safety stock values based on the SKUSafetyStockParam:SSRule column value and the SKUEffInventoryParam table values. The calculated values are reported in the Plan Analysis and SKU Projection SS pages.

If you specify the safety stock to be maintained in terms of Safety Stock Coverage Duration (SSCovDur), the SKUSafetyStockParam:SSRule value determines if the safety stock calculation is based on the independent demand or total demand quantity. For example, in a supply chain, a distribution center sends supplies to a regional distribution center and demands are placed at the distribution center and regional distribution center. If a safety stock coverage duration is specified for the distribution center, the SKUSafetyStockParam:SSRule value determines on which of the following the coverage duration is applied:

- l Total demand: Sum of the demands directly placed on the distribution center by customers (independent demands) and demands placed by the regional distribution center (dependent demands).
- l Independent demand: The demands directly placed on the distribution center by customers.

The following rules are available for the safety stock calculation:

- l 5 = Statistical Safety Stock for Independent Demand

Enter 5 in SKUSafetyStockParam:SSRule, to populate time-phased statistical safety stock values

- from the StatSS table.
- 9 = Manual - quantity based
- l

Enter 9 in SKUSafetyStockParam:SSRule, to manually define a safety stock quantity in SKUEffInventoryParam:MinSSQty. The solvers calculate the safety stock value as the SKUEffInventoryParam:MinSSQty value, considering the effective time defined in SKUEffInventoryParam:Eff.

- l 10 = Independent demand - coverage based

Enter 10 in SKUSafetyStockParam:SSRule, to calculate the safety stock value based on SKUEffInventoryParam:SSCovDur and the independent demand quantity. For example, if SSRule is 10 and SSCovDur is 7200, the safety stock value calculated must be sufficient to meet the independent demand quantity for the next five days (7200 minutes) from the Eff date.

Note : MAP does not support this rule. If SKUSafetyStockParam:SSRule is 10 and MAP is used to generate the supply plan, it plans with SKUSafetyStockParam:SSRule as 11.

- l 11 = Total demand - coverage based

Enter 11 in SKUSafetyStockParam:SSRule, to calculate the safety stock value based on SKUEffInventoryParam: SSCovDur and the total (independent and dependent) demand quantity. For example, if SSRule is 11 and SSCovDur is 7200, the safety stock value calculated must be sufficient to meet the total demand quantity for the next five days (7200 minutes) from the Eff date.

