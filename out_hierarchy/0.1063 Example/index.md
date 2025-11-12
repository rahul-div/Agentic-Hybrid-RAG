## 0.1063 Example

|   Item | Loc   | Resource   | Production Method   | Eff       |   StepNo |   ProdRate |
|--------|-------|------------|---------------------|-----------|----------|------------|
|    145 | DLS   | DLS-MK1-FL | MK1-SFL             | 14/1/2010 |        1 |        850 |
|    145 | DLS   | DLS-MK1-FL | MK1-SFL             | 15/1/2010 |        1 |        975 |

In this example for SKU 145 at DLS, the production method MK1-SFL1 and the resource DLS-MK1-FL are specified with the same step number. Both steps are the same with different production rates at a different point of time. The production rate for SKU 145 at DLS is 850 effective from 4/1/2010. Also, it has production rate as 975 effective from 5/1/2010. The production rate of 850 is effective from 4/1/2010 to 5/1/2010 and the production rate of 975 is effective from 5/1/2010. The next record's effective date (5/1/2010) becomes a discontinue date for the previous record (4/1/2010) and there is no separate discontinue field for the records in the ProductionStep table.

For a SKU, the different time-phased production steps must have the same step number and production method, with different effective dates.

