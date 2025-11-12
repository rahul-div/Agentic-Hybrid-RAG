## 2.603 Scenario 4: Requirement plan - items with co-products

For a specific planning horizon, Calculate Requirement Plan plans the requirements of a SKU, level by level, thus creating net requirements for the SKU and its co-product, based on the yield quantities defined in the ProductionYield table between the primary and the co-product items.

If the supply requirement or need date is before the effective date of production yield, then the yield is treated as zero and no supply is created.

If there is no single primary yield record defined in the ProductionYield table for a production method, then the yield quantity is treated as 1.

If there is no effective production yield record defined for a co-product item and its primary item for a production method, then the yield is treated as zero.

The SKU net requirements are planned by sorting the demands in the order of the SKU and then the need date. That is, in case of multiple SKU demands across a level, the net requirement of the SKU based on the need date is considered first and processed for the primary item. Also, its co-product based on the yield defined, and then the other SKU demands, are processed based on the sorting order of the SKU.

A SKU can be manufactured by using its own production method and that of its co-products (SKUs), depending upon the effective primary and co-product relationship in that period. If the demand is on item A, then to create a plan order, RP tries to use its own highest priority production method A1 or A2. If it is not possible to create supply with it, then RP tries to utilize its co-product's production method B1. Therefore, when creating a supply for a demand, RP tries to use its own highest priority production methods (demand on A and production method of A), depending upon the priority or the split factor, if the priority is the same for more than one of its own production methods. If the item cannot fully or partially create the supply by its own production methods, then RP tries to use its co-product item's production methods (A1 or A2), depending upon the effective relationship in the ProductionYield table defined in that period. To do this, RP considers:

The maximum production yield quantity (of B), if more than one production method has the same production yield quantity (for B).

The maximum production yield percentage (of B), if more than one production method has the same production yield percentage.

If these conditions are the same, then RP considers alphabetically.

Note : In the scenario where item A is a co-product of item B, and B a co-product of A, when RP has finished planning for SKU A demands, which is later in time than SKU B, and starts planning for SKU B, the demands of item A do not consume the co-product requirements created for item B's co-product, which is item A in this case, and replan.

