## 0.706 Use Supersession:DrawQty to model UOM conversions in Supersession

If the conversion from primary item to alternate item units is not 1:1, Supersession:DrawQty can be used to specify the number of units of an alternate item that is consumed for every unit of supersedable demand on the Primary Item. A DrawQty could represent a UOM conversion or it could represent that if the primary item is unavailable, the portion of customer demand that will transfer to the alternate item may be less than 100 percent.

The value of PrimaryItemQty on the PlanProxyInventory, RecSubInventory, RecShip and VehicleLoadLine tables is equal to Qty / Supersession:DrawQty.

