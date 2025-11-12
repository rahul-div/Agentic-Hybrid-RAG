## 0.850 moved

<!-- image -->

In this example, there are three independent demands on 5th, 7th and 9th April, whose respective distribution demands at DC are placed on 3rd, 5th and 7th April. Further, these have respective distribution demand at plant on 1st, 3rd and 5th April.

Respecting priorities of independent demands at warehouse, PlanOrder is created for the distribution demands placed at the plant. The plan order on 1st April is created for the distribution demands at 1st and 3rd April. The other two plan orders on 4th and 5th April are created for the distribution demand placed on 5th April.

200 Exp on

11-Apr

200 Exp on 200 Exp on/

14-Apr

15-Apr

PM Min • 200, Inc -

100, Res Daily Cap -

200

MSL-50

For the independent demand at warehouse on 5th April, there are two plan arrivals created from plant to DC and DC to warehouse; one plan order with expiration date 11th April is created at the plant. The plan arrivals from plant to DC (with SchedShipDate as 1st April, SchedArrivalDate as 3rd April, and 100 units quantity) and DC to warehouse (with SchedShipDate as 3rd April, SchedArrivalDate as 5th April, and 100 units quantity) have same expiration date as that of plan order created on 1st April.

For the independent demand at warehouse on 7th April, there are two plan arrivals created from plant to DC and DC to warehouse; one plan order with expiration date 11th April is created at the plant. The plan arrivals from plant to DC (with SchedShipDate as 3rd April, SchedArrivalDate as 5th April, and 100 units quantity) and DC to warehouse (with SchedShipDate as 5th April, SchedArrivalDate as 7th April, and 100units quantity) have same expiration date as that of plan order created on 1st April.

For the independent demand at warehouse on 9th April, there are two plan arrivals created from plant to DC and DC to warehouse; two plan orders with expiration dates 14th and 15th April are created at the plant. The plan arrivals from Plant to DC (with SchedShipDate as 5th April, SchedArrivalDate as 7th April, and 300 units quantity) and DC to warehouse (with SchedShipDate as 7th April, SchedArrivalDate as 9th April, and 300 units quantity) have minimum expiration date as that of plan orders created on 4th and 5th April.

Note : Only Minimum Shelf Life Duration (MSL) mentioned at the independent demand SKU level and Shelf Life Duration (SLD) mentioned at the plant level are considered for calculation of Expiry dates and requirement expiry dates of the SKU and even though the Shelf Life Duration and Minimum Shelf Life Duration mentioned apart from these locations are not considered for calculation.

