## 2.1521 MustGo recommended shipments

Recommended shipments that are needed to build vehicle loads are called must-go shipments. A MustGo recommended shipment has a RecShip:OrderPlaceDate that is less than or equal to the Build Transportation Loads option Dispatch Date + Network:MustGoDays. All shipments whose Order Place Date falls within this duration are considered to be MustGo shipments.

You can specify a value for MustGoDays at both the Network level and the process option level. If the value in Network:MustGoDays is blank, the system uses the process option MustGo Duration as the default.

Recommended shipments that are classified as MustGo by the system requires that the value of RecShip:MustGoSw be updated to Yes. When the system converts the recommended shipments to vehicle load lines during the load building process, and if the entire recommended shipment can be loaded, the corresponding recommended shipment is deleted from the database. As recommended shipments are added to load lines, the algorithm updates VehicleLoadLine:MustGoQty.

