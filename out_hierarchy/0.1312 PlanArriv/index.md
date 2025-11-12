## 0.1312 PlanArriv

| ITEM   | DEST   | SCHEDARRIVDATE   | SCHEDSHIPDATE   |   QTY |
|--------|--------|------------------|-----------------|-------|
| Item2  | DC1    | 06-03-2022       | 05-03-2022      |   200 |
| Item2  | DC1    | 07-03-2022       | 06-03-2022      |   200 |
| Item2  | DC2    | 08-03-2022       | 07-03-2022      |   200 |
| Item2  | DC2    | 09-03-2022       | 08-03-2022      |   200 |

The demand for Item1 is 200 and the excess of RM which is available at Plant cannot be stored as SKUStorableSw is set to 0 , so the excess of 800 RM should get pushed to the Item2 path.

The Plan Order of 800 is generated for Item2 and it is pushed to the downstream nodes where it can stored. The transportation capacity to move 800 units to connected DC1 is limited for two days, so plan arrival of 400 is generated for DC1 and rest is moved to DC2 based on the PushPriority defined in the Sourcing table.

