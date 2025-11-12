## 0.919 Type of customer service metric

The Statistical Safety Stock process uses the following metrics to determine whether objectives for achieving customer service are being met. You specify these customer service metrics in SKUSafetyStockParam:CSLMetric.

- l Cycle Service (CSLMetric = 1): This metric signifies the fraction of cycles in which a stockout does not occur. A stockout is defined as an occasion where the on-hand inventory drops to a level of zero. This metric is concerned with the chance, or probability of stocking out. Using this metric, a business can express a customer service target by specifying an acceptable risk of stocking out during any replenishment order cycle. For example, a 95% probability of stocking out during a replenishment cycle means, in this case, that it is acceptable to stock out, on the average, in 5 replenishment cycles out of 100.

Note : This metric is not concerned with the amount of stockout, but just the event of stockout. In other words, a company can stock out 1,000,000 units, or 1 unit. The metric does not differentiate between the two situations.

- l Unit Fill (CSLMetric = 2): This metric is specified as the percentage of demand, measured in units, that can be directly supplied out of inventory during a replenishment cycle.
- l Order Fill (CSLMetric = 3): This metric is specified as the percentage of customer orders filled completely from stock during a replenishment cycle.

