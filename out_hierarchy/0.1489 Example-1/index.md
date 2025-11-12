## 0.1489 Example 1

Consider a scenario to push the supply for an available demand with the following details:

- l SKUDeploymentParam:PushOpt =1 for all destinations
- l SKUDeploymentParam:RecShipPushOpt = 5
- l Destinations: WH1, WH2 and WH3
- l Source: PL(plant)
- l Production Method Min = 125
- l Production Method Inc = 125
- l PL to WH1: MajorShipQty=100 and MinorShipQty=25
- l PL to WH2: MajorShipQty=150 and MinorShipQty=25
- l PL to WH3 has MajorShipQty=200 and MinorShipQty=25
- l Network:TransLeadtime from source(PL) to all destinations (WH1, WH2 and WH3) is 1D

<!-- image -->

where,

Blue line - Plan Arrivals

Orange line - RecShips

The first priority demand with quantity 250 on 04-Jan at WH1 is processed first then the planned shipment demand at plant PL on 03-Jan with inventory of 112 quantity is consumed and the remaining quantity of 138 results in a plan order of 250 quantity 02-Jan, using the minimum and increment defined on the production method.

Similarly, for a demand of 190 at WH2, a planned shipment demand is placed for 200 and excess onhand quantity of 112 is consumed. The remaining quantity of 88 results in a plan order of 125 quantity 02-Jan, using the minimum and increment defined on the production method.

For a demand of 230 at WH3, a planned shipment demand is placed for 250 and excess on-hand quantity of 37 is consumed. The remaining quantity of 213 results in a plan order of 250 quantity on 02Jan, using the minimum and increment defined on the production method.

So, when the RecShips are created for the first planned shipment demand of 250, an inventory of quantity 112 is available, which is more than the Sourcing:MaxShipQty. A quantity of 100 is pushed on the same day to the destination and for the remaining planned shipment demand of 150, the supply is available on 02-Jan and which is pushed to the destination location.

Similarly, for the second and third planned shipment demands of 200 on 05-Jan and 250 on 07-Jan, RecShips are created on 02-Jan for the entire quantity.

The remaining excess of 37 quantity is non-lot sized quantity, so it is not pushed to any of the destination locations in the absence of demand.

