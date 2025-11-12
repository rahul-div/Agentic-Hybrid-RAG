## 2.1541 Step E: Build loads on current transmode using MustGo RecShips

After creating a list of recommended shipments for the current transportation mode, the algorithm tries to build loads using those recommended shipments. In this step, it tries to build loads using only MustGo recommended shipments, as follows:

1. The highest priority MustGo recommended shipments on the current transportation mode.
2. Looks for any suitable existing open loads where at least a portion of the recommended shipment can be loaded, and closes any loads that have reached maximum capacity.

The multi-pickup algorithm can only add new recommended shipments to existing multi-pickup loads (those that have VehicleLoad:LaneGroupID populated). Also, the multi-pickup algorithm must know whether existing loads are part of the same consolidated load. If you are importing loads that are part of the same consolidated load, you must link these imported loads together by populating the VehicleLoad:ConsolidatedLoadSeqnum with the same value for these loads.

3. If the full recommended shipment cannot be loaded on an existing load, opens as many loads as are necessary for the remaining quantity. Closes any loads that have reached maximum capacity.
4. Re-sorts the recommended shipments, if necessary. This is usually done if days of supply is used.
5. Repeats steps 1-4 with the next MustGo shipment. Continues to repeat these steps until all Must Go recommended shipments in the list have been loaded.

