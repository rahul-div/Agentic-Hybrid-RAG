## 0.755 Inventory

| ITEM   | LOC   | AvailDate   |   Qty |
|--------|-------|-------------|-------|
| FG1    | PL    | D1          |   100 |
| FG2    | PL    | D1          |   100 |
| FG1    | WH    | D10         |    30 |

Sourcing Lot size from PL to WH and from WH to DC =100.

Demand of stock orders at FG1@PL is placed on D8, as circular supersession is identified at plant location, it consumes its own item inventory which is released on D9. After the next demand is placed on D9 of stock order at FG1@PL, it consumes the supply which is of released stock order.

For the next demand of stock order at FG1@WH on D9, there is no item FG1 inventory available but inventory of alternate item FG2 is available of quantity 100. So, the DeepTree creates a plan proxy inventory on available date of inventory, which is D1, and consumes the alternate item for FG1 demand.

For the next demand which is on D12 at FG1@DC, it places PlanShip demand at WH on D11 where available supply from released stock order on D10 at WH location is consumed by this demand.

For last demand on D15 at FG2@DC, which places PlanShip demand on D13 at PL location where supply is available from stock order release of FG1 on D10. So, the supply of FG1 is consumed by this demand by creating a plan proxy inventory on D10, since circular supersession is defined between FG1 and FG2.

There is one more supply left to be consumed at FG1@WH on D10 of 30 quantity which is an excess supply since all the demands are satisfied with available supplies. So, pushes the excess supply by creating recommended shipment from source to destination based on the deployment parameters provided for the SKU.

