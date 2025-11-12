## 0.646 ProductionMethod details

| Item   | Loc   | ProductionMethod   |   Priority |   SplitFactor |
|--------|-------|--------------------|------------|---------------|
| A      | X     | A1                 |          1 |             1 |
| B      | X     | B1                 |          1 |             1 |
| C      | X     | C1                 |          1 |             1 |

<!-- image -->

In the example on the ProductionYield table, items mentioned in the ProductionYield:Item are Primary Items and items mentioned in ProductionYield:OutputItem are co-product items. The Production yield quantity specified is the time effective entity.

When the item mentioned in ProductionYield:Item and ProductionYield:OutputItem is the same, then the production yield specified is treated as a primary item or primary SKU production yield. For example, if production method A1 is run one time, two units of A are produced.

When the item mentioned inProductionYield:Item and ProductionYield:OutputItem are different, then the production yield specified is treated as a co-product item or co-product SKU yield. For example, if production method A1 is run one time, two units of B (co-product) are produced along with two units of A (Primary).

OH post date is 11/1/2010. Independent demands have priority as need date.

The independent demand on 3-Nov for A at X of 100 units has the highest priority and is processed first, because the projected available drops below zero on 3-Nov. Therefore, it creates the supply using its own production method (A1) and creates the plan orders of 100 units for A at X and 100 units for B at X depending on primary and co-product yields defined for the production method A1.

The co-product plan order and dependent demands for the primary SKU are created (BOM:DrawQty) based on the following calculation:

- l Co-product Plan Order Qty = (Primary SKU Plan Order Qty / Primary yield of a SKU) * Co-product yield.
- l Depdmd Qty = (Primary SKU Plan Order Qty / Primary yield of a SKU) * BOM: DrawQty.

In this example, BOM:DrawQty is 1. Therefore, the primary SKU plan order created is 100 for A at X and the co-product plan order is calculated for B at X as (100 / 2)*2=100. The Dependent Demand quantity DepDmdStatic:Qty) is calculated as (100/2) * 1=50 units.

The next priority demand of 200 units is for B at X on 5-Nov and B at X has 100 units of available supply created as the co-product supply while planning the demand of A at X. It can be consumed by this demand for B at X and for the remaining 100 units, the Plan Order is created using the own production method (B1) and creates the plan orders of 100 units for B at X, 50 units for C at X, and 50 units for D at X, depending on primary and co-product yields defined for the production method B1 as explained previously.

The next priority independent demand is on 7-Nov for C at X for 50 units. The C at X supply of 50 units available is created while planning the demand of B at X. The independent demand for C at X is satisfied with this supply. Similarly, the next priority independent demand of 50 units on 8-Nov for D at X for 50 units is satisfied by the available supply of 50 units created while planning the demand of B at X.

A SKU and its Plan Orders are treated as primary based on the Production method used. A plan order for a Primary SKU (Primary plan order) has the resource load detail and dependent demands associated with it. A co-product plan order does not have any Resource load detail and Dependent demands associated with it.

