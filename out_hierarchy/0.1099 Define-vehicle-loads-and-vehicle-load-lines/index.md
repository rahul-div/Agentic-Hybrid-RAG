## 0.1099 Define vehicle loads and vehicle load lines

The VehicleLoadLine table defines the load placed on a transportation mode. These loads are the items shipped between a source and destination. You can define the actual items that are loaded, in the VehicleLoadLine table or import loads and the items associated with the loads from an external system into the VehicleLoad and VehicleLoadLine tables respectively.

Deep Tree, MAP, and LPOpt

All solvers support vehicle load line shipments.

SPARQ

SPARQ support vehicle load line shipments. VEHICLELOADLINE.SEQNUM field should be unique for every ITEM + DEST combination.

