## 2.630 Scope

The order pegging process can peg through all types of SKUs (ReplenType=1, 2, 4, and 5). To provide a flexible order pegging process, peg with the following options.

- l Fulfillment Only : Run this process for Fulfillment SKUs only (SKU:ReplenType: 1 and 2). See Prerequisites for running Generate Supply and Demand Links based on Priority process with Fulfillment SKUs only.
- l Master Planning and Interface SKUs Only : Run this process for Master Planning and Interface SKUs only (SKU:ReplenType: 5 and 4). When using Enterprise Supply Planning and Interface SKUs only to generate the supply plan, the planning sequence will be: Generate Forecast Order, Generate Stock Order, and Calculate Master Plan.
- l Fulfillment and Master Planning using interface SKU : Run this process when you are integrating Enterprise Supply Planning with Fulfillment SKUs using Interface SKUs. This option provides visibility of the Fulfillment demands into Enterprise Supply Planning production orders. See Prerequisites for running the Generate Supply and Demand Links based on Priority process with Enterprise Supply Planning (Deep Tree) and Fulfillment SKUs using Interface SKUs.
- l GSDLBatchNum SKUs Only : Run this process for GSDLBatchNum SKUs only (SKU.ReplenType: 1, 2, 4, and 5), depending on the SKU scope selected while running the Compute Connected Network process for order pegging SKUs.

When selected this, the process is run matching the search SKUs with the GSDLBATCHNUM value from the SKU table and then SKUs are considered for processing.

Note : When interface SKU is used, the planning sequence will be: Calculate Plan, Generate Forecast Order, Generate Stock Order, Calculate Master Plan, and Calculate Plan - Deployment.

