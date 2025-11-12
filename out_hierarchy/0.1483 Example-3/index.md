## 0.1483 Example 3

Consider an independent demand is at a distribution center and SKUPlanningParam:SaleDelayDur of 5D specified on the plant (where it is getting produced) at SKU level. Capacity defined for each bucket is 24 and ProdRate defined on the step with resource as R1 is 100.

Piane

Win

DC

Priotitr

Gariut 02-Jul

81-34 R1-24

<!-- image -->

In the above example, the independent demand is on 17-July for a quantity of 500 at distribution center, the SKUPlanningParam:SaleDelayDur defined on the produced SKU is 5D and the transportation lead time defined from plant to warehouse is 1D and from warehouse (WH) to distribution center (DC) is 1D. So, the plan order considers the cumulative transportation lead time of 2D within quarantine duration and prebuilds at the plant where the SKU is getting produced by only 3 days. The plan order starts loading backwards on 10-July and 11-July for the 4800 quantity. Thus, the SchedDate becomes 12-July from which the SaleDelayDur of 5D is added and the EarliestSellDate is calculated as 17-July, which is meeting the demand on time.

For scheduled supplies, such as inventory, scheduled receipts, purchase order, and vehicle load line the SKUPlanningParam:EarliestSellDate that is provided as an input, is respected during planning.

Example 4

Consider an example of three Items,

1ALT - SaleDelayDur = 3D

2ALT - SaleDelayDur = 0D

1FG - SaleDelayDur = 5D

1ALT and 2ALT are alternate items and 1FG is the finished good that is defined as supersedable with the alternate items 1ALT and 2ALT. Though 2ALT has no SKUPlanningParam:SaleDelayDur, the SKUPlanningParam:EarliestSellDate defined on inventory for this SKU is considered while planning the supply.

R1 is the resource with a capacity of 24 units. The production rate defined on the production step is 100.

frsDur

4800

Inventory

Prtibut

1ALT 2400 ES0-14/07/2017

Exp Dt- 30/07/2017

Pliant

WH

Plant

ZALT

WH

Pridtity

Bo-ull Doxiull 0S-Jul 09-Jul DskJull D6-Jull 07-Jul 08-Jul 09-Jul D0-Jul 11-0ul

DC

- ReerSaigs wPienÖrden/ PianÄarta

Priotity

DmdExpDate

1200 E50-05/07/2017

Exp Dt-15/07/2017

1FG

3600

7200

250-20/03/2007

ESD- 13/07/2017

Exp Dt-28/07/2017

81-24 81•34 R3-24

2400

2400

ESO-20/00/891P

ESO-20/90/2947

29

<!-- image -->

The first priority independent demand on 1FG at the distribution center is on 13-July for a quantity of 3600 at distribution center, the SKUPlanningParam:SaleDelayDur defined on the produced SKU is 5D and the transportation lead time defined from plant to warehouse is 1D. The plan ship demand at warehouse is on 12-July. Since the FG is supersedable with the alternate finish goods 1ALT and 2ALT and there is inventory for 2ALT for 1200 quantity with SKUPlanningParam:EarliestSellDate as 5-July and ExpDate as 15-July, the inventory cannot be consumed as the expiry date of 2ALT inventory is earlier to the demand expiry date of 17-July. So, the planned shipment demand for the quantity of 3600 is placed at the plant location.

From warehouse to distribution center the transportation lead time is 1D, so the order considers the cumulative transportation lead time of 2D within quarantine duration and prebuilds at the plant by only 3 days and looks for the on-hand inventory. As the inventory SKUPlanningParam:EarliestSellDateis 14July, which is after the plan ship demand, it cannot be consumed and a plan order for 3600 quantity is created.

For the independent demand on 1FG for 2400 on 17-July, the inventory at the plant location with SKUPlanningParam:EarliestSellDate as well as ExpDate are within the plan ship demand date of 15-July. So, the inventory gets consumed and no plan order is created.

Example 5

Consider an example of recommended shipments with the Generate Recommended Shipments option selected on the Calculate Master Plan Process page.

<!-- image -->

2400

(ES0-20/99/12017

2400

ES0-20/09/2017

In this example, the first priority independent demand on 1FG at the distribution center is on 20-July for a quantity of 2400. The SKUPlanningParam:SaleDelayDur defined on the produced SKU is 8D and the total trans leadtime defined from plant to warehouse and warehouse to distribution center is 5D. So the planned shipment demand at the plant is on 15-July. As the SaleDelayDur is 8D, the order prebuilds by 3D and creates a plan order for 7200 quantity using the first priority production method where the minimum quantity is 7200.

For the independent demand on 1FG for 2400 on 30-July, the planned shipment demand is placed on 25-July. Though the demand does not create any supply, it consumes the existing plan order and creates a planned arrival by shipping it on 25-July.

The recommended shipments are created on the supply available date only for the demand quantity. So, recommended shipments are created as follows,

- l Plant to warehouse : Two recommended shipments are created with SchedShipDate as 12-July and SchedArrivDate as 14-July
- l Warehouse to distribution center : Two recommended shipments are created with SchedShipDate as 14th July and SchedArrivDate as 17th July

The SKUPlanningParam:EarliestSellDate for all the shipments is 20-July.

SPARQ

Does not support this feature.

