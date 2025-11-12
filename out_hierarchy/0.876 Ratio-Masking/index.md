## 0.876 Ratio Masking

For example, if you enter the following data:

MSEMaskOpt= 1, MSEMaskMinVal= 0.5 and MSEMaskMaxVal= 1

or

ErrorMaskOpt= 1, ErrorMaskMinVal= 0.5 and ErrorMaskMaxVal = 1

Ratio masking for a single SKU is computed as follows:

If at 01/01/2017, historical actual= 100 and forecast= 200, then ratio = 100/500 = 0.2.

Similarly, the ratios for the remaining time buckets are calculated as follows:

As shown above, if the ratio value is less than or greater than MSEMaskMaxVal, the process masks the records and discards the buckets while calculating WMAPE.

