## 0.875 l Masking at the SKU level

You can configure the input values for SKU level masking in the MSEMaskOpt, MSEMaskMinVal and MSEMaskMaxVal columns of the SKUSafetyStockParam table.

- o MSEMaskMinVal: Specifies the minimum value for masking the data point. It should be read as a decimal for ratio masking and as a percentage for percentage masking.
- o MSEMaskMaxVal: Specifies the maximum value for masking the data point. It should be read as a decimal for ratio masking and as a percentage for percentage masking.
- o MSEMaskOpt: Specifies the masking options within the demand WMAPE error calculation. The options are:
- n 0: No masking. Here, MinVal and MaxVal are not considered.
- n 1: Outliers are masked using ratio masking. Here, 0&lt;MSEMaskMinVal&lt;1 and MSEMaskMaxVal&gt;1.
- n 2: Outliers are masked using percentage masking. Here, MSEMaskMinVal is between 0 and 100, MSEMaskMaxVal&gt; MSEMaskMinVal and MSEMaskMaxVal &lt;=100.

