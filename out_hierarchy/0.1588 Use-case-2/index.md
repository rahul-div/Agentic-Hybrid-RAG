## 0.1588 Use case 2

Following is the data setup for the use case:

- l Network lead time between PL and WH = 1 day
- l Network lead time between WH and DC = 2 days
- l FG1 is the finished good in this case.
- l PL has inventory available at different times that is 50 quantity is available on 1st January, 70 quantity is available on 2nd January, 50 quantity is available on 3rd January, and 200 quantity is available on 4th January.
- l WHhas available inventory of 60 quantity on 1st January.

- l RecShipPushOpt is 3 for all sources and PushOpt is 1 for all destinations.
- l Sourcing:MajorShipQty and Sourcing:MinorShipQty is 1 for all shipments.
- l Following are the details of the two Vehicle Load Lines (VLL) in movement between PL and WH:

|        |   SourceStatus DestStatus |   SourceStatus DestStatus |        | SchedShipDate SchedArrivDate   |   Quantity |
|--------|---------------------------|---------------------------|--------|--------------------------------|------------|
| VLL I  |                         1 |                         1 | 02-Jan | 03-Jan                         |         70 |
| VLL II |                         3 |                         1 | 03-Jan | 04-Jan                         |         80 |

