## 0.1344 SKU based planning

Master planners who often review plan data by SKU instead of Need Date prefer to use SKU-based planning instead of the order-based planning that the algorithm uses by default. Users who need this feature, use priority weights where Need Date does not have the highest priority.

SKU-based planning tries to provide a plan in which:

- l Demand orders consume on-hand inventory whose Schedule Date is as close (in time) as possible to the demand need date.
- l Minimum inventory level is maintained throughout the planning horizon.
- l Supply orders are pegged to the demand orders that are closest (in time) to the supply orders.

The Calculate Master Plan process tries to create supply for demand orders based on the demand priorities. However, the resulting supplies (plan orders, plan arrivals, and plan purchases) are not necessarily created based on the demand order need date, but on the date when the projected available (taking into account safety stock orders) falls below zero.

You can enable SKU-based planning by setting the SKUBASEDPLANNING property in the sre\_node\_ config\_props table. By default this property is set to 'Yes'. To disable SKU-based planning set the property to 'False'.

