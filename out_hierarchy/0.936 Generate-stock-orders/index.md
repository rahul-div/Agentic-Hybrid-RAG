## 0.936 Generate stock orders

The safety stock values calculated based on the SKUEffInventoryParam table are considered during planning and the safety stock orders are created in the StockOrder table. After supplies are created for safety stock, the StockOrderStatus table is updated with information on how the safety stock orders are met- partially met, unmet, satisfied on time, late, and so on.

For example:

The SKUEffInventoryParam table values are as follows:

| Item   | Loc   | Eff       |   MinSSQty |
|--------|-------|-----------|------------|
| FG1    | DC    | 3/4/2013  |        100 |
| FG1    | DC    | 3/10/2013 |        150 |
| FG1    | DC    | 3/17/2013 |         50 |

The plan duration is 365 days. The plan start date in 03/04/2013. The StockOrder table is created as follows:

| Item   | Loc   |   SeqNum | NeedDate   |   Qty | AvailDate   | MaxLateDur   |
|--------|-------|----------|------------|-------|-------------|--------------|
| FG1    | DC    |        1 | 03/04/2013 |   100 | 03/10/2013  | 6D           |
| FG1    | DC    |        2 | 03/10/2013 |   150 | 03/17/2013  | 7D           |
| FG1    | DC    |        3 | 03/17/2013 |    50 | 03/03/2014  | 352D         |

If the supplies to meet the safety stock levels are available on time, the StockOrderStatus table is updated as follows:

| Item   | Loc   |   SeqNum | SchedDate   |   SchedQty | SchedStatus   |
|--------|-------|----------|-------------|------------|---------------|
| FG1    | DC    |        1 | 3/4/2013    |        100 | MET           |
| FG1    | DC    |        2 | 3/10/2013   |        150 | MET           |
| FG1    | DC    |        3 | 3/17/2013   |         50 | MET           |

