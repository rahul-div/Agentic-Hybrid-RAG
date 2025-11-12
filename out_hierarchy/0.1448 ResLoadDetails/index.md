## 0.1448 ResLoadDetails:

| Item   | Loc   |   Step | Whenloaddate   |   LoadQty |   SupplyQty |
|--------|-------|--------|----------------|-----------|-------------|
| X      | Y     |      1 | 1/1//2010      |        16 |         800 |
| X      | Y     |      1 | 2/1/2010       |        05 |         400 |
| X      | Y     |      1 | 3/1/2010       |        04 |         300 |

In this example, the resource is loaded for 16 units on 1/1/2010, 5 units on 2/1/2010, and 4 units on 3/1/2010. Plan orders (SupplyQty) created are 800 units on 1/1/2010, 400 units on 2/1/2010, and 300 units on 3/1/2010.

Minimum Production Duration for production family PF1 is 1 day. The look-ahead duration for the SKU is 90 days. Daily Resource capacity is 24 units.

When OPC is run, it loads the production family PF1 on 1/1/2010. It loads 16 units and to fill the remaining minimum production duration, it looks ahead to get the resource load of 8 units. It pulls ahead resource load from February 2010 (5 units on 2/1/2010 ). However, the production rate in February 2010 is 80 whereas it is 50 in January 2010. It loads 8 units in January 2010 to accommodate 5 units of load from February 2010 (plan order of 400 units as ProductionStep:ProdRate is 80 units). (ResLoadDetail:LoadQty = PlanOrder:Qty/ProductionStep:ProdRate).

Pushing and pulling the resource loads, OPC considers the production rates of the buckets in which it is loading. If the production rates are different from the bucket from which the resource loads are pulled ahead or pushed back, it converts the resource loads accordingly.

Note : If the time-phased production rates and Fixed Resource Requirement (FRR) are defined in the data model, and a specific load detail is pushed or pulled across the time horizon, FRR also increases or decreases depending on the change in the production rate. This constrains MPII by allocating an incorrect capacity.

