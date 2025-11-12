## 0.1479 Notes :

- l Quarantine hold duration must be specified at the SKU level for a finished good only at its production location.
- l Only the SKUs that have quarantine duration respect the quarantine hold periods.
- l Finished goods production is scheduled to meet the independent demand (customer order demand and forecast demand) requirements at the customer location after the produced lot is quarantined and available for shipping to the customer.
- l Shipments cannot be made from the enterprise locations, to the customer locations using the inventory that is still under quarantine.

- l All finished goods with a quarantine hold period have their inventory lots at all locations specified with EarliestSellDate. Customer demand is met on or after the EarliestSellDate of the inventory lots.
- l All finished goods with a quarantine hold period have the production WIP lots at the production locations specified with EarliestSellDate. Customer demand is met on or after the WIP lot EarliestSellDate of the finished goods.
- l All purchased goods with a quarantine hold period require the vendor to provide the EarliestSellDate for the purchased lots. Customer demand is met on or after the EarliestSellDate of these purchased lots.
- l All distribution replenishments orders provide the visibility of EarlestSellDate to the destination location. The EarliestSellDate for the distribution orders is derived based on EarliestSellDate of source inventory lot, production WIP lot, and production order.
- l Quarantine hold period is not supported for BOM subordinates.
- l Quarantine hold period is not inherited from BOM subordinates to the finished goods.

