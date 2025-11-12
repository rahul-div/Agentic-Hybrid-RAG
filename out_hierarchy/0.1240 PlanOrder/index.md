## 0.1240 PlanOrder

| Item   | Loc   | StartDate   |   Qty | SchedDate   | NeedDate   |   OrderType |
|--------|-------|-------------|-------|-------------|------------|-------------|
| 1BOM   | X     | 11/11/2015  |  3000 | 11/12/2015  | 11/12/2015 |           0 |
| 2BOM   | X     | 11/11/2015  |  1000 | 11/12/2015  | 11/12/2015 |           0 |
| 2BOM   | X     | 11/11/2015  |  2000 | 11/12/2015  | 11/12/2015 |           0 |
| FG     | X     | 11/12/2015  |  1000 | 11/13/2015  | 11/13/2015 |           0 |
| FG     | X     | 11/13/2015  |  2000 | 11/15/2015  | 11/20/2015 |           1 |

All material planning of subordinate quantities will be performed first such that all required quantities for both the subordinates are scheduled on 11/12/2015 even though the subordinate 2BOM is required at a later period.

