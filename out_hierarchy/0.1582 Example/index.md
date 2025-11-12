## 0.1582 Example :

Network inventory projections makes user informed on inventory in movement from source to the destination location in every period. Consider the following scenario:

- l Plant (PL) and Warehouse (WH) constitutes a network
- l Network lead time is five days between PL and WH
- l FG is the finished good in movement between PL and WH
- l Consider a Plan Ship demand is created for FG to be shipped from PL on 1st January.
- l This creates a Plan Arrival of FG from PL arriving on 6th January at WH.
- l There is no information on 1st, 2nd, 3rd, 4th, and 5th January of this movement of plan ship from PL or plan arrival to WH.
- l A Network Inventory TVQ (for example, IntraNetworkPlanShip) will provide an update on this plan ship at PL on 1st, 2nd, 3rd, 4th, and 5th January.
- l Another Network Inventory TVQ (for example, IntraNetworkPlanArriv) provides an update on this plan arrival at WH on 1st, 2nd, 3rd, 4th, and 5th January.
- l Network Inventory TVQs provides continuous visibility of inventory in every period.
- l A detailed example of network inventory is illustrated in this use case.

The following diagram illustrates the above scenario for Network Inventory Projection:

<!-- image -->

