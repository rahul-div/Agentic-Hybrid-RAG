## 0.981 Enable MAP Stock Order Planning

In the Generate Master Plan (MAP) process page, if the Enable Stock Order Planning check box is selected, during planning the MAP solver reads safety stock requirements as stock orders from the StockOrder table and after planning writes the results of stock order planning to the StockOrderStatus table.

The Field descriptions updates the StockOrder table based on the inputs from the SKUSafetyStockParam, SS, SSTemplate, and SSTemplateData tables.

In the Generate Master Plan (MAP) process page, if the Enable Stock Order Planning check box is selected, the MAP solver does not consider the SKUEffInventoryParam:MinSSQty and SKUEffInventoryParam:SSCovDur values during stock order planning.

The stock order planned quantity (StockOrderStatus:SchedQty) is available as supply on the StockOrder:AvailDate and any demand (CustOrder, Fcstorder, or StockOrder) whose NeedDate is after the stock order available date, can consume the supply . In the pegging related tables, the stock order supply type is displayed as Safety Stock (8). If there is no demand after the first stock order available date, the stock order supply is pegged to the Demand Excess Supply (supply type is 12).

In the Generate Master Plan (MAP) process page, if the Enable Stock Order Planning check box is not selected, during planning the MAP solver reads the MinSSQty and SSCovDur values from the SKUEffInventoryParam table (SKUSafetyStockParam:SSRule 9,10, and 11) and the output is written to the StockOrder and StockOrderStatus tables.

