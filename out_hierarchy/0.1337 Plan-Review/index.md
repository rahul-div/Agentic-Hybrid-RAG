## 0.1337 Plan Review :

- l When this parameter value is set to 1 , Firm Supply (Production Order) will look out for Intermediate WIP or Stock and capacity availability at the upstream buffer.
- l In this case, there is a firm production order of 100 with ExplodeSw as 1 for WIP\_FG1@PLANT01.
- l The Supply Plan for the Intermediate WIP is generated in tune with the incoming firm production order of 100 units.
- l In this mode, resources are made flexible, so first solver will consume the capacity of the primary and then overload the primary or alternate resource to generate the feasible supply plans.
- l The netted planned purchase orders will also be placed after consuming the available inventory of RM at the upstream buffer of a supply chain. In this use case, OnHand inventory of 30 units are first consumed and then places an additional order of 70 units to support the WIP planning for upstream buffers.

