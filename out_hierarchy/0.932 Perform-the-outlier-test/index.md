## 0.932 Perform the outlier test

The outlier test is performed only, when DFU:NumYears is 3 or 4, and when the value of the outlier factor (DFU:SEOutlierFactor) is non-zero. In addition:

- l The test is performed according to the value of the SEOutlierFactor and SEOutlierOpt columns of the DFU table.
- l The SEOutlierFactor determines the lower and upper bound limitation of seasonal factors. The set of value is reciprocal. For example, if the value of SEOutlierFactor is 3, then the upper bound factor is 3 and the lower bound factor is 1/3.
- l SEOutlierOpt allows you to determine how to handle anomalous data. Option 1 is the default value, which means the anomalous data is ignored. Option 2 means that a substitute value of either the upper-bound or lower-bound value or the average value is used.

For example, to illustrate the use of SEOutlierOpt 1 and 2, consider that, DFU:NumYears = 4 and SEOutlierOpt = 2, so the upper-bound value = 2 and the lower-bound value = 1/2:

|   2003 |   2004 |   2005 |   2006 |
|--------|--------|--------|--------|
|    1.2 |    1.3 |      1 |    4.5 |

- l Average = [(1.2 + 1.3 + 1.0 + 4.5) / 4] = 2
- l Upper-bound value = Average x 2 = 2 x 2 = 4
- l Lower-bound value = Average x 1/2 = 2 x 1/2 = 1
- l A value of 4.5 is seen as anomalous data.

The seasonality factor for Period 1 of 4 years is calculated as:

- l With SEOutlierOpt = 1, SF = (1.2 + 1.3 + 1/0) / 3 = 1.17
- l With SEOutlierOpt = 2, 4.5 is substituted by the lower of the average value of 2 or the upperbound value of 4. In this case, the lower value of 2 is used, so SF for Period 1 = (1.2 + 1.3 + 1.0 + 2) / 4 = 1.375

In addition, with this option, if there is any data with a value less than 1.0, then the higher of the average of 2 or the lower-bound value of 1 is used to substitute the anomalous data.

In this case, after the Calculate Season Error process has run, and the SeasonError:Factor is stored at a DFU level, the value is transferred to the SKU level via the Transfer Forecast process with the Transfer Season Error option selected, and stored in the DFUToSKUSeasonErr.

Seasonality factors are then multiplied to StatSS:Qty in order to calculate the SKUProjStatic:StatSS, based on the value in SKUSafetyStockParam:StatSSAdjOpt.

