## 0.773 Usecase 3

Consider PIPOSW is enabled at the raw materials for the above usecase.

- l F2 will consume raw material of F3 at RM3 first rather than using the supply at F2@DC. So a quantity of 30 at RM3 will be consumed to meet 30 units of the demand (remaining RM3:0).
- l F2 will consume raw material from F1 as it has the supersession priority of 2. The remaining 10 units from RM1 will be consumed to meet the remaining 10 units of F2 which fulfills the demand of F2 (remaining RM1:0).
- l Now F1 and F3 are not planned as the raw material is fully consumed by F2.

<!-- image -->

| Item   | AltItem   | Loc   |   Altitempriority |
|--------|-----------|-------|-------------------|
| F2     | F1        | DC    |                 1 |

