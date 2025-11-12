## 0.874 WMAPE supports historical outliers masking

An outlier is a data or observation point that lies outside the expected range of values. Masking Historical Outliers functionality allows you to remove the outlier data points to compute WMAPE. The data point is termed as an outlier if the ratio of historical actual to forecast demand is either too low or high.

Outliers can be masked either by ratio or percentage.

- l Ratio masking

Observation points with calculated ratio values outside the specified range of minimum and maximum mask values are considered as outliers and masked. Here, the minimum value is SafetyStockParam:MSEMaskMinVal or and maximum value is SafetyStockParam:MSEMaskMaxVal.

- l Percentage masking

First, the calculated ratio values are arranged in ascending order. The observation points that fall in the lower x% and upper x% are masked, where you give the x value.

When Apply Masking is selected on the Calculate WMAPE process page, the masking is performed either at the SKU level.

