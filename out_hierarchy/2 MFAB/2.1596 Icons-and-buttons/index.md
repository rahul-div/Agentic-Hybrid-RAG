## 2.1596 Icons and buttons

- l Reset : Undo the changes you made in the RecShips or VehicleLoads panel since the last time Commit is clicked.
- l Commit : Saves the changes made in the RecShips or VehicleLoads panel to the database.
- l Multi Pickup: Toggles the Load Manager from Point to Point mode to Multipickup Mode.
- l Re calculate DOS : The DOS column is re-calculated for both the RecShip and VehicleLoads panel.
- o DelayDur: The delay duration for a RecShip or VehicleLoadLine indicates the lateness of this supply. A value of 0 indicates that this supply is on-time. A value greater than 0 indicates the supply is late by DelayDur.

For a RecShip, DelayDur is calculated as if the recommended shipment is converted into a VehicleLoadLine with the same SchedArrivDate.

- o Days of Supply: The days of supply for a RecShip or VehicleLoadLine indicates the duration of forward coverage based on constrained supply on or before SchedArrivDate and total demand. Recommended Arrivals are not considered constrained supply.

For a RecShip, Days of Supply is calculated as if this Recommended Shipment is converted into a VehicleLoadLine with the same SchedArrivDate.

