## 0.1510 Example: 2

Consider a scenario where there are independent demands defined at different locations with the following details:

- l SKUDemandParam: FcstAdjRule =8 for all SKUs where independent demands are defined.
- l Item: PerishableSW is set to 1 for all the finished goods.
- l SKUPerishableParam: MinShelfLifeDur = 10D and ShelfLifeDur = 15D
- l SKUDmdGroupParam: MinShelfLifeDur = 4D, Loc = WH and DmdGroup = Group1
- l SKUDmdGroupParam: MinShelfLifeDur = 2D, Loc = WH and DmdGroup = Group2
- l SKUDmdGroupParam: MinShelfLifeDur = 5D, Loc = DC and DmdGroup = Group3
- l SKUDmdGroupParam: MinShelfLifeDur = 7D, Loc = DC and DmdGroup = Group4
- l Destinations: WH and DC
- l Source: PL(plant)
- l Production Method Min = 4800
- l Production Method Inc = 2400
- l PL to WH: MajorShipQty=1 and MinorShipQty=1
- l WHto DC: MajorShipQty=1 and MinorShipQty=1
- l Network:TransLeadtime from source(Plant) to WH is 1D and WH to DC destination is 1D

<!-- image -->

Loe

Mn he

SoliSe Res

1 4300 2400

2 4300 2400|

O R1

0 R3

24/0ay

SUPerishablepar an

where, text highlighted in green are MSLs defined at the SKUDmdGroupParam:DmdGroup level.

- l CustOrder1: Qty=2400, Priority=1, Loc=DC, DmdGroup=Group1, NeedDate=11th-Jul
- l CustOrder2: Qty=2400, Priority=2, Loc=DC, DmdGroup=Group2, NeedDate=15th-Jul
- l CustOrder3: Qty=2400, Priority=3, Loc=WH, DmdGroup=Group3, NeedDate=16th-Jul
- l CustOrder4: Qty=2400, Priority=4, Loc=WH, DmdGroup=Group4, NeedDate=18th-Jul

CustOrder1 for 2400 units is processed at DC on 05-Jul. The planned shipment demand at plant PL on 03-Jul, is not satisfied due to constraints and moved at the independent demand level to 06-Jul. Thus, the planned shipment demand at plant is placed on 04-Jul and a plan order is created with scheduled date as 04-Jul and Expiry date as 19-Jul for 4800 units, of which 2400 is consumed by this demand.

Similarly, for CustOrder2 with demand of 2400 units at DC on 15-Jul and demand Expiry Date as 22-Jul, a planned shipment demand is placed for 2400 on 13-Jul. The excess plan order quantity is not consumed by this demand due to freshness and a plan order is created for 4800 units on 13-Jul with Expiration date as 28-Jul.

For CustOrder3, with a demand of 2400 units at WH on 16-Jul and demand Expiry Date as 20-Jul, a planned shipment demand is placed for 2400 units on 15-Jul. The excess plan order quantity is not consumed by this demand as the expiration date on the plan order is 28-Jul, which is later than the demand Expiry date.

Finally, for CustOrder4, with a demand of 2400 units at WH on 18-Jul and demand Expiry Date as 20-Jul, a planned shipment demand is placed for 2400 units on 17-Jul. Due to unavailability of supply, a plan order is created on 17-Jul with Expiry date as 01-Aug.

SPARQ

Does not support this feature.

