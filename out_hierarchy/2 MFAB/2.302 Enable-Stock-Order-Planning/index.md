## 2.302 Enable Stock Order Planning

If the check box is selected, during planning the MAP solver reads safety stock requirements as stock orders from the StockOrder table and after planning writes the results of stock order planning to the StockOrderStatus table.

if the check box is not selected, during planning the MAP solver reads the MinSSQty and SSCovDur values from the SKUEffInventoryParam table and the output is written to the StockOrder and StockOrderStatus tables.

