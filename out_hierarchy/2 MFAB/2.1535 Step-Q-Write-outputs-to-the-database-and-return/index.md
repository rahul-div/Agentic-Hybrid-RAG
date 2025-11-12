## 2.1535 Step Q: Write outputs to the database and return

The system writes the outputs from the process, as follows:

- l All loads and load lines created by or updated by the system (imported loads) are written to the VehicleLoad and VehicleLoadLine tables.
- l If two recommended shipments of the same item are on a load, the system creates a single load line for this item. In other words, there are never two or more load lines for the same item on the same load.
- l The system writes the status of the source of the load to VehicleLoad:LBSource.
- l The system writes the status of the source of the load line to VehicleLoadLine:LBSource.

Vendor-

VI

DC

- l The system deletes from the database all recommended shipments that are fully converted to a load line. For partially loaded recommended shipments, the quantity on the recommended shipment is updated to display only the quantity that is not yet loaded.
- l The system updates various flags for the load lines that are either created or modified. Those flags are VehicleLoad:VendorMinMetSw, TransmodeMinMetSw. ToleranceCapMetSw, MaxCapacityMetSw, and LSRuleMetSw.

