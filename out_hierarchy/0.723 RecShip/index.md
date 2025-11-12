## 0.723 RecShip

There is a PlanShip demand of 100 on 4th April of 100 quantity at FG1 and there is an inventory available is FG2, FG3 and FG4 of quantity 10, 20 and 30 respectively, so RecShip is created from PLANT to WH of FG1, FG2, FG3 and FG4 with a quantity of 40, 10, 20 and 30 respectively with same HeaderSeqNum so that it groups the RecShip to respect the lot size of the new item FG1 which is 100.

In this case AvailDate of inventory for FG2, FG3 and FG4 is 04/01, 04/02 and 04/03 respectively and plan order of primary item FG1 is created on 04/04, which pulls AvailtoShipDate as 04/04 of all the supplies of alternate items based on the new item while grouping the lot size and considers new item lot size.

| ITE M   | SOU RCE   | DE ST   | AVAILTOS HIPDATE    | SCHEDSHI PDATE       | SCHEDARR IVDATE     |   Q TY | PRIMAR YITEM   |   PRIMARYI TEMQTY |   SEQ NUM |   HEADERS EQNUM |   TY PE |
|---------|-----------|---------|---------------------|----------------------|---------------------|--------|----------------|-------------------|-----------|-----------------|---------|
| FG 3    | PLA NT    | W H     | 04/04/2021 00:00:00 | 04/04/202 1 00:00:00 | 04/05/2021 00:00:00 |     20 | FG1            |                20 |         3 |               1 |       4 |
| FG 4    | PLA NT    | W H     | 04/04/2021 00:00:00 | 04/04/202 1 00:00:00 | 04/05/2021 00:00:00 |     30 | FG1            |                30 |         2 |               1 |       4 |
| FG 1    | PLA NT    | W H     | 04/04/2021 00:00:00 | 04/04/202 1 00:00:00 | 04/05/2021 00:00:00 |     40 | FG1            |                40 |         1 |               1 |       1 |
| FG 2    | PLA NT    | W H     | 04/04/2021 00:00:00 | 04/04/202 1 00:00:00 | 04/05/2021 00:00:00 |     10 | FG1            |                10 |         4 |               1 |       4 |
| FG 3    | WH        | DC      | 04/05/2021 00:00:00 | 04/05/202 1 00:00:00 | 04/06/2021 00:00:00 |     20 | FG1            |                20 |         7 |               5 |       4 |
| FG 2    | WH        | DC      | 04/05/2021 00:00:00 | 04/05/202 1 00:00:00 | 04/06/2021 00:00:00 |     10 | FG1            |                10 |         6 |               5 |       4 |
| FG 1    | WH        | DC      | 04/05/2021 00:00:00 | 04/05/202 1 00:00:00 | 04/06/2021 00:00:00 |     40 | FG1            |                40 |         5 |               5 |       1 |
| FG 4    | WH        | DC      | 04/05/2021 00:00:00 | 04/05/202 1 00:00:00 | 04/06/2021 00:00:00 |     30 | FG1            |                30 |         8 |               5 |       4 |

