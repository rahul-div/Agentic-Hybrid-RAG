## 0.647 Scenario 2

When you create co-product supply based on the yield quantity defined in the ProductionYield table between the primary and co-product item:

- l If the supply requirement or need date is earlier to the effective date of production yield, then the yield is treated as zero and there will not be any supply created.
- l If there is no single primary yield record defined in the ProductionYield table for a production method, then the yield quantity is treated as 1.

- l If there is no effective production yield record defined for a co-product item and its primary item for a production method, then the yield is treated as zero.

A SKU can be manufactured by using its own Production Method and/or its Co-product items (SKU) production method depending upon effective primary and co-product relationship in that period (As seen in the table given below). If the demand is on A, then to create a plan order, it will try to use its own production method A1 or A2. If it is not possible to create supply with it, then it tries to utilize its co-product production method B1. Therefore, when creating a supply for a demand, it tries to use its own production methods (Demand on A and Production Method of A) depending upon the priority or the split factor if priority is same for more than one of its own production methods.

If the item cannot create the supply fully or partially by its own production methods, then it tries to use its co-product item (SKUs) production methods (B1 or B2) depending upon the effective relationship in the ProductionYield table in that period. To create the supply by its co-product item (SKU), it considers:

- l Maximum production yield quantity (of B), if more than one production method has the same production yield quantity (for B)
- l Maximum production yield percentage (of B), if more than one production method has the same production yield percentage
- l If these conditions are the same, then it considers alphabetically.

