## 0.1546 WIPs Availability - Inventory

| Lot   | Item   | Loc   |   Quantity | Avail Date   | ExpDate    |
|-------|--------|-------|------------|--------------|------------|
| LOT9  | INT1   | Plant |        100 | 01-01-2022   | 16-08-2022 |
| LOT12 | INT2   | Plant |        100 | 01-01-2022   | 14-08-2022 |
| LOT19 | FG     | DC    |        100 | 01-01-2022   | 16-07-2022 |
| LOT20 | FG     | Plant |        100 | 01-01-2022   | 06-08-2022 |

For the above example, the Shelf-Life Attribute Date requirement value will be the Date Requirement.

ГN'1

RM1

RM2

RM3

RM4

EXPDATE:- 16-

08-2022

| Need Date / Due Date   |   MSL (Minutes) | Item       | Lot Expiry               | Date Requirement                                       | Shelf Life Date Requirement   |
|------------------------|-----------------|------------|--------------------------|--------------------------------------------------------|-------------------------------|
| 02-07- 2022            |           14400 | FG         | 16-07-2022               | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 02-07-2022+10=12- 07-2022     |
| 09-07- 2022            |           43200 | INT1, INT2 | (16-08-2022, 14-08-2022) | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-08-2022                    |

INT2

FG-CP@Plant

Supply chain representation to fulfill Order 2 (Demand)

<!-- image -->

MIN (ExpDate) of all the RMs, INT and FG lot will get inherited to the Finished Goods product and will also be written in the output tables.

PlanArriv - Output Table

| Item   | Dest   | ExpDate    |   Quantity |
|--------|--------|------------|------------|
| FG     | DC     | 12-07-2022 |        100 |
| FG     | DC     | 14-08-2022 |        100 |

Plan Order - Output Table

EXPDATE: - 14-08-2022

RM1

03-2022

RM2

03-2022

| Item   | Loc   | SchedDate   |   Quantity | ExpDate    | Logic                       |
|--------|-------|-------------|------------|------------|-----------------------------|
| INT1   | PLANT | 07-07-2018  |        100 | 16-08-2022 |                             |
| INT2   | PLANT | 07-07-2018  |        100 | 14-08-2022 |                             |
| FG     | PLANT | 08-07-2018  |        100 | 14-08-2022 | min (16-08-2022,14-08-2022) |

