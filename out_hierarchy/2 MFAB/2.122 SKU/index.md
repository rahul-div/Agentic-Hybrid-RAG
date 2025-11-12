## 2.122 SKU

| Item   | Loc   |   ReplenType |    OH |   EnableOpt |   PlanLevel |
|--------|-------|--------------|-------|-------------|-------------|
| FG     | DC    |            5 | 10000 |           6 |           0 |
| FG     | Plant |            5 |     0 |          13 |           1 |
| SFG    | Plant |            5 |     0 |           4 |           2 |
| RM1    | Plant |            5 | 55000 |           8 |           3 |
| RM2    | Plant |            5 | 55000 |           1 |           3 |
| RM3    | Plant |            5 | 55000 |           1 |           3 |
| RM4    | Plant |            5 | 55000 |           1 |           2 |

For the FG (Item)at DC (Loc) SKU, the SKU:EnableOpt column value is 6 . In the InstanceMap table, the instances associated with 6 are ESP1 and S&amp;OP . Therefore, when the instance selected in the Instance field of the Application Header is ESP1 or S&amp;OP , this SKU is loaded as an input to the planning engine.

When the instance selected in the instance field is ESP1 , from the InstanceMap table the application identifies the corresponding identifiers ( 1 , 6 , 8 , and 13) . All records, in the instance enabled tables, whose EnableOpt values are 1 , 6 , 8 , or 13 are loaded as inputs. Therefore, the following records of the SKU table are loaded as inputs:

- l FG at DC
- l FG at Plant
- l RM1 at Plant
- l RM2 at Plant
- l RM3 at Plant
- l RM4 at Plant

