## 0.1583 Use case 1

Following is the data setup for the use case:

Warehouse

PL

WH

DC

Inventory

1000,

1-Jan

1-Jan

200

4-Jan"

500

6-Jan

5-Jan*

ShipDate - 04-Jan

ArrivDate - 07-Jan

ShipDate = 05-Jan

ArrivDate = 08-Jan

200

7-Jan

500

8-Jan

9-Jan

- l Network lead time between PL and WH = 3 days

ShipDate - 07-Jan

- l Network lead time between WH to DC = 2 days
- l FG1 is the Finished Good used in this case
- l PL has 1000 quantity as an inventory of FG1
- l Demand situation at DC:
- o Independent demand for FG1 of 500 quantity is placed at DC on 10th January, it translates to dependent demand at the upstream location (WH) on 8th January due to 2 days network lead time between WH and DC. Similarly, demand at WH translates to dependent demand at PL on 5th January due to 3 days network lead time between PL and WH.
- o Independent demand for FG1 of 200 quantity is placed at DC on 09th January, it translates to dependent demand at upstream location (WH) on 7th January due to 2 days network lead time between WH and DC. Similarly, demand at WH translates to dependent demand at PL on 4th January due to 3 days network lead time between PL and WH.
- l Since inventory is available only at the PL so Plan Arrivals will be required at DC for the required quantity on 9th and 10th Jan. Plan Ships will be generated at WH on 7th and 8th January for Plan Arrivals at DC in 9th and 10th January respectively as Network lead time is 2 days between WH and DC.
- l Plan Arrivals will be required at WH on 7th and 8th January for Plan Ship demands at WH. So, Plan Ships will be generated at PL on 4th and 5th January for Plan Arrivals at WH in 7th and 8th January respectively as Network lead time is 3 days between PL and WH. Considering the above scenario, below is the status of projections at different locations:

<!-- image -->

