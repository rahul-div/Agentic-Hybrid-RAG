## 2.1536 Use the Multi Pick Up Load Builder feature

The Multi Pick Up Load Builder algorithm of the Build Transportation Loads process builds consolidated loads using recommended shipments from multiple sources to one destination that share a single transportation mode (Network:TransMode). This multi-source/destination/transmode configuration is called a lane group. A unique group ID is assigned to the group (Network:LaneGroupID).

All sources that are part of such a lane group are considered to be either co-located or located so close to each other that the time taken to move from one source to another as part of the multi-pickup route is negligible. The transportation lead time and transportation calendar for a specific transportation mode between any source and destination in a lane group is assumed to be the same as the transportation lead time and calendar for the same transportation mode between another source and the same destination.

For example, consider three vendors sharing the same warehouse, where V1, V2, and V3 are the locations corresponding to three different vendors (sources). The distribution center is represented as DC.

<!-- image -->

The transportation lead time for Truck Load (TL) between V1 and DC is the same as the lead time between V2 and DC, and V3 and DC. The multi-pickup algorithm consolidates all selected lanes and assigns a single lane group ID. This ID is stored in the Network:LaneGroupID.

The following table illustrates the lane group ID assigned for the sources in the Network table.

| Source   | Destination   | Transportation mode   |   Lane Group ID |
|----------|---------------|-----------------------|-----------------|
| V1       | DC            | TL                    |             123 |

| Source   | Destination Transportation mode   | Destination Transportation mode   |   Lane Group ID |
|----------|-----------------------------------|-----------------------------------|-----------------|
| V2       | DC                                | TL                                |             123 |
| V3       | DC                                | TL                                |             123 |

Every entry in Network:LaneGroupID should have a corresponding entry in LaneGroup:LaneGroupID

The recommended shipments that are part of the same lane group are prioritized together. That is, the recommended shipments on V1 to DC (TL) are prioritized along with shipments on V2 to DC (TL) and V3 to DC (TL), based on the prioritization strategy that you select.

While the multi-pickup algorithm supports only one mode of transportation per lane group, it creates separate vehicle loads for each source, one for the load corresponding to V1 and DC (TL), the second for the load corresponding to V2 and DC (TL), and the third for the load corresponding to V3 and DC (TL).

The algorithm consolidates the vehicle load line (VLL) into a single vehicle load (VL) and assigns a unique ID. This is stored in VehicleLoad:ConsolidatedLoadSeqnum. These three vehicle loads are part of the same consolidated truck load created by the algorithm, so while importing these three loads as vehicle loads the next day, you must enter the VehicleLoad:ConsolidatedLoadSeqnum value. Otherwise, the algorithm treats each of these imported loads as separate loads and use new recommended shipments to fill the available capacity on each load.

Following is a step-by-step description of the algorithm. For the purposes of this discussion, the lane group/ transportation mode corresponding to the current combination refers to as current lane group and current transportation mode, respectively.

Get lstef lane groups tobe

processed

B

Check for data corelstency ard

gereete any

Get ard claily

Teconterded shipments

Sert recermended chipmeris

<!-- image -->

