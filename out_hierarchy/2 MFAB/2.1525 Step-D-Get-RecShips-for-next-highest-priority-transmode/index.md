## 2.1525 Step D: Get RecShips for next highest priority transmode

The algorithm works on a transportation mode by transportation mode basis. First, it tries to build loads using the most preferred mode and then goes to the next most preferred mode.

For example, consider that the Truck Load (TL) is the most preferred transportation mode, followed by Less than Truck Load (LTL). For the current source and destination pair, the system first builds loads on TL, followed by LTL.

This step retrieves all the recommended shipments whose primary transportation mode is the next transportation mode and creates a list. This step repeats several times until the Build Transportation Loads process has finished trying all the prioritized transportation modes available. Each iteration of the Build Transportation Loads process corresponds to building loads on a separate transportation mode.

Step E: Add unassigned Must Go RecShips from previous transmodes to current transmodes

CAUTION : The system skips this step when the first transportation mode in the list of transportation modes is being processed.

For all iterations that follow the first iteration of the Build Transportation Loads process, in this step, the system adds Must Go recommended shipments to the current group from previous groups that failed to load. If the algorithm determined, while processing the previous transportation mode, that using an alternate transportation mode was a valid strategy to resolve a failed load on that transportation mode, it creates a list of all failed recommended shipments for that transportation mode. This list is a transportation mode-specific list. For example, if using an alternate transportation mode is not a valid strategy for LTL, there is not a list of failed recommended shipments for LTL.

As each transportation mode is processed, all the recommended shipments from the original list (created in Step A) whose primary transportation mode is the current transportation mode, are retrieved (Step D). To this list, the algorithm adds recommended shipments from all the failed builds on previously processed transportation loads.

Step F: Re-sort recommended shipments, if necessary

CAUTION : The system skips this step when the first transportation mode in the list of transportation modes is being processed.

For all iterations that follow the first iteration of the Build Transportation Loads process, the system resorts recommended shipments, if necessary. In Step E, the system does not only add recommended shipments from the failed-load lists of previously process transportation modes to the list of recommended shipments to be processed on the current transportation mode, but also change all the dates on those shipments to accommodate the new lead times. Because of these changes, the system must re-prioritize the list of recommended shipments to be processed on the current transportation mode.

CAUTION : If a recommended shipment was originally a MustGo shipment, it always remains a MustGo shipment regardless of transportation mode changes.

Step G: Build loads on current transmode using MustGo RecShips

After creating a list of recommended shipments for the current transportation mode, the algorithm tries to build loads using those recommended shipments. In this step, it tries to build loads using only MustGo recommended shipments, as follows:

1. Holds the highest priority MustGo recommended shipments on the current transportation mode.
2. Looks for any suitable existing open loads where at least a portion of the recommended shipment can be loaded.

The system first tries to load to an existing open vehicle load. These are loads that were either imported from an external system or created by the algorithm in previous steps. In order for the system to at least partially load a recommended shipment on an existing vehicle load, the load must meet the following criteria:

- l The load is flagged to accept recommended shipments. The VehicleLoad:LoadSw is set to Yes. On imported loads only, you can manually specify whether recommended shipments can be added to existing loads using the VehicleLoad:LoadSw.
- l The RecShip:DepartureDate is on or before than the VehicleLoad:ShipDate + Sourcing:PullForwardDur. This condition is subject to relaxation by Buffer time logic.
- l The RecShip:DepartureDate should be within the Sourcing:PullForwardDur.
- l The shipping calendar (Sourcing:ShipCal) must be open for the recommended shipment on the vehicle load's ship date. This condition is subject to relaxation by buffer time logic.
- l The available to ship date (RecShip:AvailToShipDate) on the recommended shipment is on or before the VehicleLoad:ShipDate - the Sourcing:LoadDur applied over open instances of the source SKUs Working calendar (SKUPlanningParam:WorkingCal).
- l The arrival calendar (Sourcing:ArrivCal) must be open for the recommended shipment on arrival date of the vehicle loads (VehicleLoad:ArrivDate).
- l Some reasonable portion of RecShip:Qty should fit on the load.

If there are several existing loads that satisfy these criteria, the system uses the loads with the earliest ShipDate. If the recommended shipment cannot be completely loaded on the first load that satisfies the criteria, the system tries to split the recommended shipment and load one part of it on the first load. The remaining quantity is loaded on the next eligible existing load. See Determine the quantity of recommended shipments to be loaded on an existing load.

Finally, the system closes any loads that have reached maximum capacity.

3. If the full recommended shipment can not be loaded on an existing load, opens as many loads as is necessary for the remaining quantity. Closes any loads that have reached maximum capacity.

The rules for determining the quantity to be loaded on a new load are the same as those for determining the quantity to be loaded on an existing load (the only difference is that the available capacity on a new load is the maximum capacity). See Build partial loads on an existing vehicle load to determine the number of new loads to be opened and what the recommended shipment quantity should be.

4. Repeats steps 1-3 with the next MustGo shipment. Continues to repeat these steps until all the MustGo recommended shipments in the list have been loaded.

