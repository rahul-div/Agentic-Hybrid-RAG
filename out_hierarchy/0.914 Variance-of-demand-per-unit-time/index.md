## 0.914 Variance of demand per unit time

You can calculate or specify the variance of unit time demand (Mean Squared Error, or MSE) as one of the parameters in the calculation of variance of demand over replenishment lead time. To specify the mean square error as either a time-phased or time-invariant value, populate the MSE table.

The SKUSafetyStockParam:CalcMSERule column determines whether and how the SKU MSE option on the Statistical Safety Stock process calculates the MSE for the associated SKU. Four CalcMSERules determine how the MSE can be calculated:

- l User-defined (CalcMSERule = 1). If you specify this option, SKU MSE does not calculate MSE. Instead, the system assumes that you have imported MSEs for these SKUs. If you want to use externally calculated time-phased error statistics in the calculation of MSE you should specify this option.
- l Map DFUs MSE (CalcMSERule = 2). In this case, the MSE:MSE is estimated using the MSE of the DFUs to which the SKU maps. The DFU-level MSEs are calculated by Demand. Error statistics are captured at the DFU level and must be converted to the SKU level. In other words, the Statistical Safety Stock process (with the SKU MSE option selected) calculates MSE for this SKU by mapping MSE from associated DFUs.

