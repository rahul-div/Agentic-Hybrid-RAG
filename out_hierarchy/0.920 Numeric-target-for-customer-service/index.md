## 0.920 Numeric target for customer service

The numeric target for the customer service metric is defined in SKUSafetyStockParam:StatSSCSL. For a time-phased customer service level, the CSL data is specified in CSLTemplateData:Value. In either case, you specify this percentage as a value between 0 and 1. The numeric target works in conjunction with the metric type you specify in SKUSafetyStockParam:CSLMetric. For example, CSLMetric = 1 (Cycle Service) and StatSSCSL = 0.8 implies that statistical safety stock should be calculated in such a way as to allow for stockouts in, at most, 20% of replenishment cycles.

