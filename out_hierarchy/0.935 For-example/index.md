## 0.935 For example:

| Item   | Loc   | Eff      |   MinSSQty |   MaxOHQty |   MaxCovDur |   SSCovDur |
|--------|-------|----------|------------|------------|-------------|------------|
| FG1    | DC    | 1-Jul-99 |        250 |       1000 |      525600 |          0 |
| FG1    | DC    | 1-Aug-99 |        400 |       1000 |      525600 |          0 |
| FG2    | DC    | 1-Jul-99 |          0 |       1000 |      525600 |       7200 |
| FG2    | DC    | 1-Aug-99 |          0 |       1000 |      525600 |      10080 |

The previous SKUEffInventoryParam table records mean the following:

The FG1@DC SKU must have a safety stock level of 250 units from 1-Jul-99 to 31-Jul-99 and 400 units from 1-Aug-99.

Starting from 1-Jul-99, the FG2@DC SKU must have a safety stock level that covers the next five days (7200 minutes) of demands. Starting from 1-Aug-99, the FG2@DC SKU must have a safety stock level that covers the next seven days (10080 minutes) of demands.

