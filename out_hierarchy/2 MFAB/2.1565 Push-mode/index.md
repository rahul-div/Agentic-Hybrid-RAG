## 2.1565 Push mode

Select Push mode to direct Load Manager to ship the product as soon as possible. With the Push option, Load Manager sets the ship date of the load (VehicleLoad:ShipDate) to the latest available to ship date (RecShip:AvailToShipDate+ Sourcing:LoadDur) of its component recommended shipments.

This ensures that the maximum number of recommended shipments are included in the load. The load contains the recommended shipment with the latest RecShip:AvailToShipDate , plus all shipments with earlier RecShip:AvailToShipDate.

VehicleLoad:ArrivDate is set to VehicleLoad:ShipDate + (RecShip:DeliveryDate - RecShip:DepartureDate) of first RecShip that is placed in the load. Each time you add a recommended shipment with a later RecShip:AvailToShipDate to the load, the system updates VehicleLoad:ShipDate and VehicleLoad:ArrivDate.

