## 0.775 Determine the level of each SKU

The Level SKUs process uses the Sourcing and BOM tables and determines the level of each SKU. Level 0 SKUs are destination SKUs or SKUs that do not have destinations or child nodes. Level 1 SKUs are sources or subordinates that replenish the SKUs at Level 0. The highest level consists of source or subordinate SKUs that do not have sources or subordinates. For example, you can have the following SKU hierarchy:

<!-- image -->

You must run the Level SKUs process the first time before you run the Calculate Master Plan, Generate Master Plan (MAP), or Generate Master Plan (LpOpt) process. After that, you only need to run the Level SKUs process if additions or deletions have been made to the Sourcing, SKU, or BOM tables.

1. From the directory, open the Level SKUs process page.
2. Select a predefined scenario against which you want to run the process.
3. Click Actions &gt; Run . The process calculates a value for each SKU and item and updates the SKU:PlanLevel and Item:PlanLevel columns.

