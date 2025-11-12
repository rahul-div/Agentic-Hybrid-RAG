## 0.1543 CustOrder

| Item   | Loc   | MinShelfLifeDur (Minutes)   | Need Date   |   Quantity |   Order ID |
|--------|-------|-----------------------------|-------------|------------|------------|
| FG     | DC    | 14400                       | 02-07-2022  |        100 |          1 |
| FG     | DC    | 43,200                      | 09-07-2022  |        100 |          2 |
| FG     | DC    | 28800                       | 16-07-2022  |        100 |          3 |

WIP Availability - Inventory

| Lot   | Item   | Loc   |   Quantity | Avail Date   | ExpDate    |
|-------|--------|-------|------------|--------------|------------|
| Lot1  | RM1    | Plant |        100 | 01-01-2022   | 02-07-2022 |
| Lot4  | RM2    | Plant |        100 | 01-01-2022   | 16-08-2022 |
| Lot7  | INT1   | Plant |        100 | 01-01-2022   | 02-07-2022 |
| Lot10 | INT2   | Plant |        100 | 01-01-2022   | 16-08-2022 |
| Lot14 | FG     | DC    |        100 | 01-01-2022   | 09-08-2022 |
| Lot18 | FG     | DC    |        100 | 01-01-2022   | 12-07-2022 |
| Lot16 | FG     | DC    |        100 | 01-01-2022   | 05-08-2022 |
| Lot21 | RM4    | Plant |        100 | 01-01-2022   | 16-08-2022 |
| Lot22 | FG-CP  | DC    |        100 | 01-01-2022   | 16-08-2022 |

Solver should be able to derive the date requirement based on the above logic considering both material and capacity available for manufacturing and inventory for end product. For the above example Shelf-Life Attribute Date requirement value will be calculated as shown below. Below examples explains the logic for calculating the Shelf-Life Date Requirement when the demand can be met on-time as Inventory Lots are available to meet the demand Due Date or Need Date is considered to derive the Shelf-Life Date Requirement.

| Need Date/Due Date   |   MSL (Minutes) | Item   | Lot Expiry   | Date Requirement                                       | Shelf-Life Date Requirement   |
|----------------------|-----------------|--------|--------------|--------------------------------------------------------|-------------------------------|
| 02-07-2022           |           14400 | FG     | 12-07-2022   | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 02-07-2022+10=12- 07-2022     |
| 09-07-2022           |           43200 | FG     | 09-08-2022   | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-08-2022                    |
| 16-07-2022           |           28800 | FG     | 05-08-2022   | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 05-08-2022                    |

Supply chain representation to fulfill Order 1 (Demand)

RM3

INTI

<!-- image -->

MIN (ExpDate) of all the RMs, INT and FG lot will be inherited to Finished Goods product and will also be written in the Supply Plan tables, PlanArriv and CustOrderStatus.

| Item   | Dest   | ExpDate    |   Quantity |
|--------|--------|------------|------------|
| FG     | DC     | 12-07-2022 |        100 |
| FG     | DC     | 08-08-2022 |        100 |
| FG     | DC     | 05-08-2022 |        100 |

