## 0.649 ProductionMethod details

| Item   | Loc   | ProductionMethod   |   ProductionMethod |   Priority | SplitFactor   | Eff Disc   |
|--------|-------|--------------------|--------------------|------------|---------------|------------|
| A      | X     | A1                 |                  1 |        0.4 | 3/4/2010      | 1/1/1970   |
| A      | X     | A2                 |                  1 |        0.6 | 1/1/1970      | 1/1/1970   |
| B      | X     | B1                 |                  2 |        1   | 3/4/2010      | 3/10/2010  |

Demend SkU

Delmend Units and Pil used

Tire (wench)

B-50

A 100

B-200 A100

A-100

B-50

E150

A75

,E400

A-100

<!-- image -->

In the previous scenario, in the ProductionYield table, the primary SKU and its related co-product SKU yields are defined with different production methods. OH post date is 3/1/2010. The primary SKU and co-product SKU have independent demands with needdate as priority.

The independent demand on A for 100 units is on 3-Mar. This demand is of higher priority and is processed first. The primary item production yield defined on the production method is later than the supply requirement or need date. There is no other effective production method specified. Meet late and Meet early on the Independent demand are specified as zero. Therefore, this independent demand is not met. The next priority demand is on 5-Mar for A of 100 units. In this example, the primary item's effective production methods have the same priority and it selects the higher split factor production method A2. For this production method, the primary item yield is 2 and its co-product item yield is 1. Therefore, the PlanOrder of 100 units is created for A and 50 units for B on 3/5/2010 (PlanOrder:SchedDate).

For the next priority demand on A for 100 units on 7-Mar, it tries to create the plan order by using production method A1 as the previous demand had used A2 production method, and it tries to maintain 0.6 and 0.4 factors. For production method A1, the primary item production yield is not mentioned. Therefore, the primary item yield for this production method is considered as 1. The PlanOrder of 100 units is created for A and 200 units for B on 3/7/2010 (PlanOrder:SchedDate). For the next priority demand for B of 300 units on 9-Mar, supply from the earlier created co-product plan orders of 250 units is available for consumption and to plan the remaining 50 units of this demand it considers the own production method. The Plan orders created are 50 units for B and 100 units for A based on the production yields defined in the ProductionYield table.

For the next priority demands for B of 150 units, 100 units, and 100 units on 3/11/2010, 3/13/2010, and 3/15/2010 respectively, the own production method is not effective when supply is required or needed. Therefore, the supply is created based on the higher yield co-product production method and if the higher yield is the same, it then creates using higher yield percentage. If the higher yield percentage is also the same, it selects based on the alphabetical order as explained earlier.

Production yield percentage is calculated as follows:

A=100

Yield Percentage= (Effective production yield quantity of co-product item in that period/ Sum of effective production yield quantities of all items defined against that production method in that period) * 100.

