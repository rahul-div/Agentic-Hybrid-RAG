## 0.1509 Example: 1

9UPeichabieparan

MSL

100

2400

EpD-05/0:2007

RN24

6. ShelfLifeDur is considered as plan horizon, when item is perishable and a record is not defined in SKUPerishableParam.

2420 EpD -2907000m

2400

2420 Ep D1-0508/207

2400

Consider a scenario to push the supply for an available demand with the following details:

- l SKUDemandParam: FcstAdjRule =8 for all SKUs where independent demands are defined.
- l Item: PerishableSW is set to 1 for all the finished goods.
- l SKUPerishableParam: MinShelfLifeDur = 10D and ShelfLifeDur = 20D
- l SKUDmdGroupParam: MinShelfLifeDur = 7D, Loc = DC and SKUDmdGroupParam :DmdGroup = Group1
- l SKUDmdGroupParam: MinShelfLifeDur = 2D, Loc = DC and SKUDmdGroupParam:DmdGroup = Group2
- l Destinations: WH and DC
- l Source: PL(plant)
- l Production Method Min = 2400
- l Production Method Inc = 2400
- l PL to WH: MajorShipQty=1 and MinorShipQty=1
- l WHto DC: MajorShipQty=1 and MinorShipQty=1
- l Network:TransLeadtime from source(Plant) to WH is 1D and WH to DC destination is 1D

<!-- image -->

where, text highlighted in green are MSLs defined at the demand group level in SKUDmdGroupParam.

Two customer orders are defined with the following details:

- l CustOrder1: Qty=2400, Priority=1, DmdGroup=Group1, NeedDate=17th-Jul
- l CustOrder2: Qty=2400, Priority=2, DmdGroup=Group2, NeedDate=19th-Jul

So, two inventories of 2400 units are defined for the FG at plant with the following details:

SLD

200

QUARANTINE - O DAYS

theory

Plant

DC

B

PMI

hen

FG

PM2

FG

R1-24 R1-24

3-U

WV970

Dee

Plicity

WI9TD WISTO

4300

|5p D-130712017

Capacky Profue

100

100

4800

Ep D -25/072017

100

MSL

SLD

150

4300

|50 D-0106/2017

- l Inv1: AvailDate= 01st-Jul, ExpDate = 20th-Jul R1-24 R1-24 R1-24 R1-24

- l Inv2: AvailDate= 10th-Jul, ExpDate = 29th-Jul

*2400

2400

The first customer order for 2400 units on 17th-Jul is processed at WH. For the planned shipment demand at PL on 15th-Jul, Inv1 cannot be consumed as its expiry date is 20th-Jul and the demand expiry date is 24th-Jul (considering MSL for SKUDmdGroupParam:DmdGroup). So, Inv2 is consumed for the planned shipment.

Similarly, for the second customer order at DC with demand expiry date as 21-Jul, a planned shipment demand is placed for 2400 units and a plan order is created as the expiry date of Inv1 is 20th-Jul.

