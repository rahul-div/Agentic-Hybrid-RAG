## 0.1225 PlanOrder

| Item   | Loc   | StartDate   | SchedDate   | NeedDate   |   Qty |   OrderType |
|--------|-------|-------------|-------------|------------|-------|-------------|
| BOM    | X     | 1-Jul       | 2-Jul       | 2-Jul      |  1000 |           0 |
| 1FG    | X     | 2-Jul       | 3-Jul       | 3-Jul      |   100 |           0 |
| 2FG    | X     | 3-Jul       | 6-Jul       | 6-Jul      |   400 |           1 |
| 1FG    | X     | 6-Jul       | 8-Jul       | 8-Jul      |   200 |           1 |
| 2FG    | X     | 8-Jul       | 9-Jul 12:00 | 10-Jul     |   150 |           1 |
| 1FG    | X     | 9-Jul 12:00 | 11-Jul      | 11-Jul     |   150 |           1 |

The excess consumption process tries to consume all available bulk into the parent SKU. The process considers the highest volume SKU priority within ExcessLookAheadDur and then the highest priority parent outside the duration. All remaining bulk is planned for the highest priority parent.

