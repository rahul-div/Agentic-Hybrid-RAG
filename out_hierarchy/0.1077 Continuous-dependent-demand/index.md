## 0.1077 Continuous dependent demand

With Inventory Recognition - Continuous Dependent Demand, the Calculate Master Plan process recognizes the resource load from the first step of the production method to create the dependent demands. This allows just-in-time flow of materials from the earlier stages of manufacturing to the later stages. This continuous flow of material allows you to plan larger minimum runs while reducing the overall lead time for those large runs.

When Inventory Recognition - Continuous Dependent Demand is enabled, multiple dependent demand orders are created for a plan order proportional to the resource load details of the first step of the production method. Each dependent demand order quantity is proportional to the first production method step ResLoadDetail:LoadQty and the need date of the dependent demand order is the corresponding ResLoadDetail:WhenLoaded time.

To enable Inventory Recognition - Continuous Dependent Demand, set BOM:DrawType =1. Inventory recognition can be enabled with or without inventory visibility. For more information, see Set inventory visibility.

The following example illustrates the results of the Inventory Recognition - Continuous Dependent Demand with the inventory visibility.

- l ProductionMethod:MinQty = 200
- l ProductionMethod:LoadOpt = 1 (variable loading)
- l ProductionMethod has two production method steps.
- l ProductionMethod:SplitOrderSw = 1
- l BOM:DrawType = 1

|                 | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|                 | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| DepDmdOrder     |           | 70/30     | 0         | 60        | 10/30     |           |           |           |           |
| Capacity Step 1 |           | 100       | 0         | 60        | 10/30     |           |           |           |           |
| Load            |           | 70/30     | 0         | 60        | 10/30     |           |           |           |           |
| Capacity Step 2 |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Load            |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Supply          |           |           |           |           |           |           | 70        | 100       | 30        |
| Demand          |           |           |           |           |           |           |           |           | 100       |
| Priority        |           |           |           |           |           |           |           |           | 1         |
| SchedQty        |           |           |           |           |           |           |           |           | 100       |
| SchedStatus     |           |           |           |           |           |           |           |           | 1         |

Split plan order details are as follows:

| Plan Order   |     |          |          |          | Resource Load Details   | Resource Load Details   | Resource Load Details   |
|--------------|-----|----------|----------|----------|-------------------------|-------------------------|-------------------------|
| Plan Order   |     |          |          |          | Step                    | When Loaded             | Load Quantity           |
| 1            | 30  | Period 8 | Period 8 | Period 4 | 1                       | Period 4                | 30                      |
| 1            | 30  | Period 8 | Period 8 | Period 4 | 2                       | Period 8                | 30                      |
| 2            | 100 | Period 8 | Period 7 | Period 1 | 1                       | Period 1                | 30                      |
| 2            | 100 | Period 8 | Period 7 | Period 1 | 1                       | Period 3                | 60                      |
|              |     |          |          |          | 1                       | Period 4                | 10                      |
|              |     |          |          |          | 2                       | Period 7                | 100                     |
| 3            | 70  | Period 8 | Period 6 | Period 1 | 1                       | Period 1                | 70                      |
| 3            | 70  | Period 8 | Period 6 | Period 1 | 2                       | Period 6                | 70                      |

