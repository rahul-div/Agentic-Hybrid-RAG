## 0.1295 Push excess inventory

In a sourcing relationship, if the demand at the destination location is less than the supply, an excess supply exists at the source location. If the source location is a no-carry buffer or has a maximum onhand constraint, that is, SKU:StorableSw or SKUEffInventoryParam:MaxOHQty is 0 , the excess supply cannot be stored and must be pushed to a downstream location. If there are multiple downstream locations, you can specify the factor by which you want to split the supply and push it to the downstream locations.

Deep Tree, MAP, SPARQ

Do not support the feature.

LPOpt

1. In Sourcing:PushFactor, for an item, source, and destination combination, enter the factor by which the excess supply must pushed from the source location to the destination location.

Note : Even when Sourcing:PushFactor is 0 (default value), the demand placed on the destination location is planned.

2. In the Define Optimization Goals process page, enter the Respect proportional usage by factor objective, for the solver to consider the proportional factors when the Generate Master Plan (LpOpt) process is run.

