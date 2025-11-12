## 0.900 Calculate safety stock

Calculate safety stock enables you to select a method by specifying a Safety Stock Rule in SKUSafetyStockParam:SSRule. The system calculates safety stock values based on the rule you select, then reports safety stock in Plan Analysis and SKU projection SS.

The rules for calculating safety stock fall into four categories: manual, forward coverage, statistical safety stock, or a combination of forward coverage and statistical safety stock.

- l Manual

If you want to manually set a safety stock quantity, set SKUSafetyStockParam:SSRule to 1. With this rule, the system calculates safety stock as either a quantity that you set in SS:Qty or the absolute minimum stock (SKUSafetyStockParam:MinSS), whichever is greater.

