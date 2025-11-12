## 0.1078 Continuous loading

When Inventory Recognition - Continuous Loading is enabled, the algorithm loads the multiple sequential steps of a production method to reduce the overall lead time of the order. With this loading option, the algorithm must recognize the resource load from the last step of the production method in each bucket to load the earlier steps in the earlier buckets. This allows the work in progress from the earlier steps to flow to the next steps for each bucket load. This continuous flow of material allows you to plan larger minimum runs while reducing the overall lead time for those large runs.

With this feature, the algorithm loads the last step of the production method to load part of the plan order in a specific bucket. The earlier steps of the production method are loaded in proportion to the last step load quantity. The algorithm then continues to load the remainder of the plan order for the last production method step in the bucket before the last step load. This process continues until the entire plan order is loaded for all the steps. The overall loading allows the flow of work in progress from one step to the next sequential step in parts of the overall plan order.

To enable Inventory Recognition - Continuous Loading, set ProductionMethod:LoadOpt = 4. Inventory recognition can be enabled with or without the inventory visibility. For more information, see Define inventory visibility parameters .

The following example illustrates the results of Inventory Recognition - Continuous Loading with the Inventory Recognition - Continuous dependent demand and inventory visibility features.

- l ProductionMethod:MinQty = 200
- l ProductionMethod:LoadOpt = 4 (continuous loading)
- l ProductionMethod has two production method steps.
- l ProductionMethod:SplitOrderSw = 1
- l BOM:DrawType = 1

<!-- image -->

|                 | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|                 | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| DepDmdOrder     |           |           |           |           | 10        | 60/40     | 60        | 30        |           |
| Capacity Step 1 |           |           |           |           | 40        | 100       | 60        | 40        |           |
| Load            |           |           |           |           | 10        | 60/40     | 60        | 30        |           |
| Capacity Step 2 |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Load            |           |           |           |           |           | 0         | 70        | 100       | 30        |
| Supply          |           |           |           |           |           |           | 70        | 100       | 30        |
| Demand          |           |           |           |           |           |           |           |           | 100       |
| Priority        |           |           |           |           |           |           |           |           | 1         |
| SchedQty        |           |           |           |           |           |           |           |           | 100       |
| SchedStatus     |           |           |           |           |           |           |           |           | 1         |

