## 2.1546 Step J: Write outputs to the database and return

The system writes the outputs from the process, as follows:

1. All loads and load lines created by or updated by the system (imported loads) are written to the VehicleLoad and VehicleLoadLine tables. The loads written to the database by the multi-pickup algorithm are still point-to-point loads, but they are consolidated point-to-point loads. The pointto-point loads that form a single consolidated load are linked together by the same VehicleLoad:ConsolidatedLoadSeqnum.
2. The system writes the status of the source of the load to the VehicleLoad:LBSource column.
3. The system writes the status of the source of the load line to VehicleLoadLine:LBSource.
4. The system deletes from the database all recommended shipments that have been fully converted to a load line. For partially loaded recommended shipments, the quantity on the recommended shipment is updated to display only the quantity that is not yet loaded.
5. The system updates various flags for the load lines that are either created or modified. Those flags are VehicleLoad:VendorMinMetSw, TransmodeMinMetSw, ToleranceCapMetSw, MaxCapacityMetSw, and LSRuleMetSw, and LaneGroupMinMetSw

