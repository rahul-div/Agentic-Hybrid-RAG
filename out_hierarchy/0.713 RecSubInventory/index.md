## 0.713 RecSubInventory

If a supersedable demand is met by an alternate item supply, which is a local demand then record is populated in RecSubInventory table.

In this example, independent demand at DC of FG1 with 100 quantity is satisfied by an alternate item supply which is sent through RecShip from PLANT to DC and RecSubInventory record is created with 200 quantity of FG2 since DrawQty is defined as 2 in the supersession table.

| ITEM   | LOC   | AVAILDATE           |   QTY |   DRAWQTY |   TYPE | PRIMARYITEM   |   PRIMARYITEMQTY |
|--------|-------|---------------------|-------|-----------|--------|---------------|------------------|
| FG2    | DC    | 04/06/2021 00:00:00 |   200 |         2 |      2 | FG1           |              100 |

