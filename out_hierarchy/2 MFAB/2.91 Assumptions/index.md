## 2.91 Assumptions

- l The item details in the SKU table are as follows:
- l The forecasted demand of the spare parts for a horizon of 6 months, that is available in the SKUExternalFcst table, is as follows:
- l The demand unit cost and demand unit margin of the items in the SKUDemandParam table are as follows:

| Item   | Loc    | OHPost (MM/DD/YYYY)   |
|--------|--------|-----------------------|
| Item1  | Store1 | 01/01/2020            |
| Item2  | Store2 | 01/01/2020            |
| Item3  | Store3 | 01/01/2020            |
| Item4  | Store4 | 01/01/2020            |
| Item5  | Store2 | 01/01/2020            |

| Item   | Loc    | StartDate (MM/DD/YYYY)   | Dur (minutes)     |   Qty |
|--------|--------|--------------------------|-------------------|-------|
| Item1  | Store1 | 01/01/2020               | 262080 (182 days) |  9900 |
| Item2  | Store2 | 01/01/2020               | 262080 (182 days) | 18640 |
| Item3  | Store3 | 01/01/2020               | 262080 (182 days) | 37000 |
| Item4  | Store4 | 01/01/2020               | 262080 (182 days) | 59877 |
| Item5  | Store2 | 01/01/2020               | 262080 (182 days) | 88767 |

| Item   | Loc    |   IndDmdUnitCost |   IndDmdUnitMargin |
|--------|--------|------------------|--------------------|
| Item1  | Store1 |               12 |                 13 |

| Item   | Loc    |   IndDmdUnitCost |   IndDmdUnitMargin |
|--------|--------|------------------|--------------------|
| Item2  | Store2 |               13 |                 43 |
| Item3  | Store3 |               14 |                 45 |
| Item4  | Store4 |               16 |                 19 |
| Item5  | Store2 |               12 |                 34 |

