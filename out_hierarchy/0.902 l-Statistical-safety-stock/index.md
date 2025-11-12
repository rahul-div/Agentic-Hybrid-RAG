## 0.902 l Statistical safety stock

The statistical safety stock approach determines safety stock based on the level of customer service you want to achieve and maintain. For example: you can minimize the carrying costs of an item subject to satisfying, routinely from stock, 95% of all demands.

To tell the system to calculate safety stock based on statistical safety stock, set SKUSafetyStockParam:SSRule to 5 (Statistical safety stock for independent demand).

- l Forward coverage and statistical safety stock

If you want the system to calculate safety stock using a combination of forward coverage and statistical safety stock based on customer service targets, set SKUSafetyStockParam:SSRule to 4 (Total forward coverage plus statistical safety stock for independent demand) or 8 (Forward coverage for total independent demand and statistical safety stock).

See SKUSafetyStockParam:SSRule.

