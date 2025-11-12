## 0.1550 CustOrder

| Item          | Loc              | ShipDate   |   MinShelfLifeDur |   Quantity |
|---------------|------------------|------------|-------------------|------------|
| SHELF05_Item1 | SHELF05_ DC_A    | 09-03-2022 |             14400 |        500 |
| SHELF05_Item1 | SHELF05_ Plant_1 | 08-03-2022 |              1440 |        300 |
| SHELF05_Item1 | SHELF05_ Plant_1 | 09-03-2022 |            144000 |        400 |

| Need Date/Due Date   |   MSL (Minutes) | Item     | Lot Expiry                | Date Requirement                                       | Shelf Life Date Requirement   |
|----------------------|-----------------|----------|---------------------------|--------------------------------------------------------|-------------------------------|
| 08-03-2022           |            1440 | RM1, RM2 | (12-03- 2022,10-03- 2022) | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-03-2022+1=09- 07-2022      |
| 08-03-2022           |            1440 | RM3, RM4 | (12-03- 2022,10-03- 2022) | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-03-2022+1=09- 07-2022      |
| 08-03-2022           |            1440 | INT1     | 10-03-2022                | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-03-2022+1=09- 07-2022      |
| 08-03-2022           |            1440 | INT2     | 10-03-2022                | Shelf Life Attribute Value                             | 08-03-2022+1=09-              |

| Need Date/Due Date   |   MSL (Minutes) | Item   | Lot Expiry   | Date Requirement                                       | Shelf Life Date Requirement   |
|----------------------|-----------------|--------|--------------|--------------------------------------------------------|-------------------------------|
| 08-03-2022           |            1440 | FG     | 10-03-2022   | Shelf Life Attribute Value >=(Due Date /AskDate + MSL) | 08-03-2022+1=09- 07-2022      |

MIN (ExpDate) of all the RMs and INT lots will be inherited to the Finished Goods product and will also be written in the below output tables.

