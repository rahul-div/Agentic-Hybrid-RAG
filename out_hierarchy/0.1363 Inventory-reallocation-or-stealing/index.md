## 0.1363 Inventory reallocation or stealing

This feature is used to generate a plan in which demands consume the on-hand inventory that has a schedule date nearest to the demand need date. This enables the following:

- l Maintain a low inventory profile.
- l Create supply not based on demands but based on the necessity to create supply, when the projected available quantity for a SKU is tending towards negative.

For example, in the following inventory profile, there is an inventory of 120 units available at A. There is a low priority demand for 100 units at B. There is a planned consumption of 70 units at C and 50 units at D.

<!-- image -->

If inventory reallocation is enabled, 100 units of the inventory available from A is consumed at B to meet the demand request at B. 50 units are produced at C and 50 units at D. The inventory profile is as follows:

<!-- image -->

If inventory reallocation is disabled (the InventoryReallocationSw or SKUBasedPlanning field is set to Off ), the inventory profile is as follows:

A

A

100

100

120

120

100

<!-- image -->

Instead of reallocating or stealing the 100 units for the demand at B, 100 units are produced at B. If there are capacity constraints at B and the production can happen only at C, the inventory profile is as follows:

<!-- image -->

The demand request at B is met late.

