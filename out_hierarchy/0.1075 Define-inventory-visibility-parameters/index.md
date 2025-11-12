## 0.1075 Define inventory visibility parameters

With inventory visibility, the Calculate Master Plan process recognizes that the resource load from the last step of the production method could be projected as available on-hand inventory in the SKUProjStatic table. This inventory visibility enables master planners to compare the ResLoadDetail and SKUProjStatic tables.

To enable inventory visibility, set ProductionMethod:SplitOrderSw =1.

Inventory visibility is applicable only when the ProductionMethod load option is variable type of loading (LoadOpt is 1 or 4) and the production method has one or more valid steps that require resource loading. If LoadOpt is set for fixed loading, 2 (FixedAtFront) or 3 (FixedAtEnd), the orders are not split.

The Calculate Master Plan process implements the inventory visibility step after processing independent demand. It creates the original plan orders based on each independent demand. The original plan order is lot-sized using the Minimum, Incremental, and Maximum lot-size constraints. After processing each independent demand, the algorithm attempts to split each plan order created. Each of the original plan orders created using the ProductionMethod, whose SplitOrderSw is set to 1, is split based on the plan order loads (ResLoadDetails:LoadQty) in the last step. The last step load determines the split order quantity.

The following rules apply while creating the split plan order:

- l Each of the split orders for a specific original plan order has the same PlanOrder:HeaderSeqNum.
- l Each of the split orders for a specific original plan order has the same need date (the need date of the original plan order).
- l Each split plan order has its own set of ResLoadDetails for all ProductionSteps. The original plan order ResLoadDetails are adjusted and split as necessary to prorate the loads to represent each split plan order quantity.
- l Each split plan order has its own set of DepDmdOrders for all components in the BOM. The original plan order DepDmdOrders are adjusted and split as necessary to prorate the demand quantities to represent each split plan order quantity.
- l Each split plan order SchedDate and StartDate is computed to represent its ResLoadDetails and DepDmdOrders.

The split plan orders are not expected to respect the minimum and increment lot-sizing rules. However, the sum of the quantities of the split plan orders grouped by the same header order sequence number, respects the minimum and increment lot-sizing rules.

The following example illustrates how inventory visibility works. In this example:

- l ProductionMethod:MinQty = 200
- l ProductionMethod:LoadOpt = 1 (variable loading)
- l ProductionMethod has two production method steps.
- l ProductionMethod:SplitOrderSw = 1

|                 | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|                 | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| Capacity Step 1 |           | 100       | 0         | 60        | 40        |           |           |           |           |
| Load            |           | 70/30     | 0         | 60        | 10/30     |           |           |           |           |
| Capacity Step 2 |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Load            |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Supply          |           |           |           |           |           |           | 70        | 100       | 30        |

<!-- image -->

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |   Periods |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|             | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         |         8 |
| Demand      |           |           |           |           |           |           |           |           |       100 |
| Priority    |           |           |           |           |           |           |           |           |         1 |
| SchedQty    |           |           |           |           |           |           |           |           |       100 |
| SchedStatus |           |           |           |           |           |           |           |           |         1 |

Split Plan orders details are as follows:

| Plan Order Number   |     |          |          |          | Resource Load Details   | Resource Load Details   | Resource Load Details   |
|---------------------|-----|----------|----------|----------|-------------------------|-------------------------|-------------------------|
| Plan Order Number   |     |          |          |          | Step                    | When Loaded             | Load Quantity           |
| 1                   | 30  | Period 8 | Period 8 | Period 4 | 1                       | Period 4                | 30                      |
| 1                   | 30  | Period 8 | Period 8 | Period 4 | 2                       | Period 8                | 30                      |
| 2                   | 100 | Period 8 | Period 7 | Period 1 | 1                       | Period 1                | 30                      |
| 2                   | 100 | Period 8 | Period 7 | Period 1 | 1                       | Period 3                | 60                      |
|                     |     |          |          |          | 1                       | Period 4                | 10                      |
|                     |     |          |          |          | 2                       | Period 7                | 100                     |
| 3                   | 70  | Period 8 | Period 6 | Period 1 | 1                       | Period 1                | 70                      |
| 3                   | 70  | Period 8 | Period 6 | Period 1 | 2                       | Period 6                | 70                      |

Inventory visibility splits the plan order in a post-processing step occurring after processing each independent demand. While it splits the plan orders, Resources load details, and dependent demand orders, it does not alter upstream and downstream supplies.

SPARQ

Does not support this functionality.

