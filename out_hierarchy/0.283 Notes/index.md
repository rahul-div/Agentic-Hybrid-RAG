## 0.283 Notes :

- l The LANE search is enabled when you select the Replenishment Interval Optimization or Fulfillment application
- l Order Promiser only supports SKU-based search.

The Search list is updated accordingly.

LANE search with project optimized orders (Order Optimization)

The LANE search is designed to pull all the items within a network followed by all the related locations.

<!-- image -->

For example, when a search is executed for a Vendor A to the North DC, all the items from the Vendor A to North DC are pulled into the scenario along with the North DC to Stores 1 and store 2 SKUs. This assures that all the demands for the North DC are included in the scenario when calculating the order for Vendor A at the North DC.

If a LANE Search is executed on the North DC to Store 1 lane, the logic finds all the items that are sourced from the North DC to Store 1. This search option may produce thousands of items from multiple vendors and not just from Vendor A. This could results in excess data creation when the requirement is to calculate an order for Vendor A. Hence, this search option is not advisable in all cases.

You should use the LANE search when running Replenishment Interval Optimization Scenarios or when there is a need to create scenario in which the Project Optimized Orders process is needed to calculate a vendor order.

