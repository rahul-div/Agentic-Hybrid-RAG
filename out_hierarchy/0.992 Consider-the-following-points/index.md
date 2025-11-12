## 0.992 Consider the following points:

- l The incremental safety stock planning is applicable for the minimum quantity safety stock and not the coverage based safety stock.
- l For SKUs that are impacted by the demand planning and have minimum quantity safety stock modeled, the safety stock profile is created and is compared to the existing projected inventory.
- l An incremental plan will be done on the SKU to mitigate the difference between the safety stock requirement and the projected inventory. This will be done from the downstream SKU to the upstream SKU based on the level of the SKU. This ensures that any dependent demand and plan on the upstream SKU due to the safety stock plan on the downstream SKU is considered while comparing the Projected On Hand with safety stock requirement on the upstream SKU.

The limitation of this approach is that the incremental safety stock planning is triggered only for SKUs that are impacted due to the demand planning. If there is a supply plan edit, which does not impact any demands then this SKU will not be considered for incremental safety stock planning.

Incremental - New demand is added on 8th for a quantity of 12.

|           |   5th May |   6th May |   7th May |   8th May |   9th May |   10th May |   11th May |   12th May |
|-----------|-----------|-----------|-----------|-----------|-----------|------------|------------|------------|
| IndDmd    |        25 |         0 |         0 |        12 |         0 |          0 |          0 |          0 |
| ProjOH    |         0 |         0 |        15 |        15 |        23 |         23 |         23 |         23 |
| TotSupply |         0 |        40 |         0 |        20 |         0 |          0 |          0 |          0 |
| SS        |         0 |        10 |        10 |        10 |        10 |         10 |         10 |         10 |
| ProjAvail |         0 |         5 |         5 |        13 |        13 |         13 |         13 |         13 |
| ProjEOH   |         0 |        15 |        15 |        23 |        23 |         23 |         23 |         23 |

On 7th May, the EOH is 15 and once we add the demand of 12 on 8th May, the demand is satisfied by the EOH and an excess of 3 is left which does not meet the SS requirement of 10. There will be a shortfall of 7 units. A supply will be triggered with quantity of 20 (due to lot size) on 8th May to meet the SS. The total supply available is 3 and 20, 23 which is EOH. Quantity of 23 splits between SS (10 quantity) and excess at hand quantity of 13.

