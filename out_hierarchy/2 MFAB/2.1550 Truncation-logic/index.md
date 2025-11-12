## 2.1550 Truncation logic

Before loading a recommended shipment partially on an existing vehicle load, the Build Transportation Loads process verifies the vehicle load that must meet the eligibility criteria defined in Build partial loads on an existing vehicle load. You can model a relaxation period for the AvailToShipDate of a recommended shipment by truncating the time stamp on the AvailtoShipDate at day level.

Consider an existing open load whose ShipDate is 09/25/03, 8:14 AM where, the recommended shipment under consideration has the following attributes:

- l DepartureDate = 09/25/03, 11:53 AM
- l AvailtoShipDate = 09/25/03 10:49 AM

In this case, the Hours:Minutes part of the time stamp is truncated before evaluating the criteria for loading on existing vehicle loads. For more information, see Build partial loads on an existing vehicle load. Before evaluating the criterion 4, the algorithm verifies that the truncated Load:ShipDate Sourcing:LoadDur (applied over source SKUs Working calendar) is on or after truncated RecShip:AvailToShipDate. Both are on 09/25/03, so the load time is 0 days and it meets the specified condition.

Note : Applying the buffer time logic can lead to situations where a recommended shipment on the next day receives inadvertently grouped with a load on the previous day. Applying the truncation logic helps prevent such situations.

