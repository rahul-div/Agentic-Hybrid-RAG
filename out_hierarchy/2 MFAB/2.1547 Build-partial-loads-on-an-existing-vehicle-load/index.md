## 2.1547 Build partial loads on an existing vehicle load

To load a recommended shipment partially on an existing vehicle load, the vehicle load must meet the following eligibility criteria:

- l The VehicleLoad:LoadSw must be set to Yes to accept recommended shipments.

Note : This criterion applies only to imported vehicle loads and not to the loads that are created by the algorithm in previous iterations for the current run.

- l The RecShip:DepartureDate must be on or before than the shipment date of the load plus the Sourcing:PullForwardDur. The departure date is subject to relaxation by Buffer time. See Buffer time logic.
- l The shipping calendar must be open for the recommended shipment on the load ship date. The shipping calendar is subject to relaxation by buffer time. See Buffer time logic.
- l The RecShip:DepartureDate should be within the Sourcing:PullForwardDur.
- l The AvailToShipDate on the recommended shipment must be on or before the ShipDate of the Load - Sourcing:LoadDur applied over open instances of the source SKUs Working calendar. The AvailToShipDate is subject to relaxation by buffer time. See Buffer time logic.
- l The Arrival calendar should be open for the recommended shipment on the arrival date of the load.
- l The ArrivDate on the existing load should be before the maximum of the NeedArrivDate and the SchedArrivDate on the recommended shipment.
- l Some reasonable portion of RecShip:Qty should fit on the load.

Note : If there are several existing loads that satisfy these eligibility criteria, the algorithm uses the load with the earliest ShipDate first.

If the Build Transportation Loads process fails to add the recommended shipments that meet the eligibility criteria completely on the first load, then it splits the recommended shipments. For information, see Determine the quantity of recommended shipments to be loaded on an existing load. The remaining quantity is loaded on the next eligible existing load or loads. The algorithm iterates across all eligible existing loads, if required, to load the current recommended shipment.

If the Build Transportation Loads process fails to load the recommended shipments completely, even after exhausting the eligible existing loads, it tries to create new loads for the residual quantity on the recommended shipment. See Step G: Build loads on current transmode using MustGo RecShips, Step 3 (G3).

Determine the quantity of recommended shipments to be loaded on an existing load You can specify the maximum capacity of load for every transportation mode, in terms of multiple units of measure (UOM) such as volume, weight, units, dollars, or pallets in the TransModeCap table, as illustrated in the following table:

| Transportation mode   | UOM     |   MinCapacity |   MaxCapacity |
|-----------------------|---------|---------------|---------------|
| Truck                 | Pounds  |          4000 |         40000 |
| Truck                 | Cu. Ft  |          1200 |          2800 |
| Truck                 | Pallets |            12 |            48 |
| Truck                 | CAW     |           200 |           800 |

Note : The TransModeCap table also models the minimum capacity for loads, but this is not used to determine the quantity that can be loaded on an existing load. Only TransmodeCap:MaxCap is used for this. Exceptions are generated if the minimum capacity is greater than maximum capacity for any UOM.

After you specify the maximum capacity for the transportation mode, the load imposed by the recommended shipment on each of these UOM capacities is calculated by the algorithm. This is done using conversion factors for the UOMs. Conversion factors can be specified at the sourcing level and also at the item level in the SourcingUOMConvFactor and the UOMCategoryConvFactor tables, respectively. Both these tables define conversion factors between the default UOM (Item:DefaultUOM) and other units of measure. For a specific UOM on which the load must be calculated, the algorithm first considers the conversion factor defined in the SourcingUOMConvFactor table. If the conversion factor is not defined in the SourcingUOMConvFactor table, it uses the item-level conversion factor defined in the UOMCategoryConvFactor table.

Note : All UOMs must be defined in the UOM:UOM column.

Next, the available capacity on the existing load for each of the UOMs is calculated. The available capacity is defined as the difference between the maximum capacity and the load due to the existing load lines on the load.

If the load imposed by the current recommended shipment on all UOMs is less than or equal to the available capacity on the corresponding UOM, the recommended shipment can be fully loaded on the existing load. The available capacities are updated and the next highest priority MustGo recommended shipment is retrieved for processing.

If the load imposed by the current recommended shipment on any of the UOMs is greater than the available capacity on the UOM, the recommended shipment cannot be fully loaded on the existing load. When this occurs, the recommended shipment is split and loaded partially. The incremental quantity by which the recommended shipment is split is defined in the Sourcing:SplitQty column. This quantity is defined in terms of the default UOM specified in the Item table. Consider the following example to determine the quantity of recommended shipment that can be loaded on an existing load.

Assume the current transportation mode has capacity specified in terms of weight, volume and pallets as follows:

Max Wgt = 40,000 pounds, Max Volume = 5000 Cu.ft, Max Pallets = 40

8:00 AM

11:00 AM

The existing load has already utilized 30,000 pounds, 3000 Cu.ft and 30 pallets. The recommended shipment is for 5000 units. The UOMCategoryConvFactor table specifies weight of each unit = 5 pounds, volume = 0.5 Cu.ft. The SourcingUOMConvFactor table specifies 1 pallet = 300 units. The MinSplitQty (in terms of units) specified on the sourcing corresponding to the recommended shipment is 300 units.

