## 0.1574 Unconstrained need date for Plan Arrival, Plan Order and Plan Purchase

Unconstrained dependent demand feature allows planning of Independent demand supplies without being constrained by the availability of dependent demand supply on time and helps provide the visibility of dependent demand shortages to the planner.

An unconstrained need date is populated in Plan arrival to show better co-ordination on need date for plan arrivals based on destination supply's need date and transportation lead time between Source and Destination. This may help in showing the visibility at the plant when exactly production is needed.

This unconstrained need date takes offset by transportation lead time as it goes upstream until item changes in supply chain.

Whenever item changes while traversing upstream in a supply chain, unconstrained need date logic starts afresh from SKU onwards upstream.

Unconstrained need date is populated on plan order and plan purchase modules also. This feature works as follows:

- l Coordinated need date on the plan arrivals is based on the destination supply need date and transportation lead time between source and destination. Coordinated need date for plan orders and Plan Purchases is based on coordinated ship date of plan arrival.
- l Unconstrained (visibility) need date is propagated to all the levels for an item. When the item gets changed, this logic should reset and start afresh.
- l New columns are added for coordinated need ship date and need arrival date on plan arrival, and need date on plan order and plan purchase modules.
- l There are projections in plan analysis related to new unconstrained need date which is shown on new TVQ as a column in SKUProjStatic.

Example to illustrate the requirement of unconstrained need date:

Dependent demands at the co-pack location can be unconstrained so that the co-packer capacity is fully utilized, and dependent demand shortages can be indicated to the manufacturing plants.

- l There is one manufacturing plant, where FG1, FG2, FG3, FG4 are manufactured which are different brand/size of finished goods.
- l The finished goods are shipped to the warehouse after they are manufactured.
- l These finished goods are sent to the co-packers for packaging.
- l Co-packing is a simple process of putting them into bags. The bags contain different ratios of all brand chocolates and are sold in super markets.
- l Sometimes planning may not be able to provide all the ingredients at the same time to co-pack. Hence, they need soft-constraining of BOM at this Co-pack location which is on FG1/FG2/FG3/FG4 @ CPK. Refer the below diagram.
- l The BOM subordinates may be met late which is enabled as a part of unconstrained dependent demand feature in Deep Tree and the parent production does not get affected by the availability of the BOM.
- l Unconstrained need dates are different than need dates, if BOM subordinate is not available on time and it gets late to meet the requirement so unconstrained need dates are shown in

DC1

Plant

Make FG1

FG1

Warehouse

FG1

Co-pack

Location |

Make FG2

FG2

Make FG3

FG3

Make FG4

FG4

coordination of downstream supply availability and its need date.

- l Co-packed item is sent to DC1 and DC2 where independent demands are placed for combo pack of the finished goods.

Diagram to illustrate the business scenario for Unconstrained dependent demand:

FG1

Co-packed FG@DC1

<!-- image -->

