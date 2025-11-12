## 2.1551 Build Transportation Loads with Rolling Dispatch Date

The Build Transportation Loads process is used as a planning tool for Vendor Purchase Orders to better reflect the ordering pattern on future replenishment. You must run Build Transportation Loads over a Dispatch Duration and generate VehicleLoad/VehicleLoadLine for the entire dispatch Dispatch Duration. Within the Dispatch Duration the process runs in intervals of MustGo Duration. Every cycle of the Build Transporation Loads process goes through exactly the same logic as the regular Point-to-Point Build Transportation Loads Process.

Cycle 1

Dispatch Duration

<!-- image -->

Build Transportation Loads with Rolling Dispatch Date follows the following procedure:

- l Recommended Shipments prioritization process prioritizes Recommended Shipments that fall in the Dispatch Date and Dispatch Date + Dispatch Duration. For more information, see Prioritize recommended shipments.
- l The RecShip:MustGoSw, an output of Recommended Shipment prioritization process are updated.
- l The Build Transporation Loads process is run in intervals of MustGo Duration until the end of Dispatch Duration.
- l Every cycle of Build Transportation Loads process follows the same logical flow as that of Pointto-Point or Multi Pick Up algorithm based on the algorithm you select. For more information, see Use the Point-to-Point Load Builder feature and Use the Multi Pick Up Load Builder feature.
- l If the Rolling Dispatch Date + MustGo Duration falls outside the Dispatch Horizon then only those Recommended Shipments that are before Distpatch Duration is processed for Vehicle Load creation.

