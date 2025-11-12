## 2.1549 Buffer time logic

Before loading a recommended shipment partially on an existing vehicle load, the Build Transportation Loads process performs verify the vehicle load that must meet the eligibility criteria defined in Build partial loads on an existing vehicle load. You can specify a relaxation period for the departure date of the recommended shipment in the Build Transportation Loads process page. The relaxation period is called Buffer Time.

Note : When you model the Buffer Time, you can violate the AvailtoShipDate criterion for shipments that ship on the same day. See criteria 5 in the Build partial loads on an existing vehicle load.

For example, there are two recommended shipments with the following specifications:

- l The first recommended shipment constitutes half a load and has a DepartureDate of 8:00 AM
- l The second recommended shipment also constitutes half a load and has a DepartureShipDate of 11:00 AM. The AvailtoShipDate of this recommended shipment is 11:00 AM
- l Assume that the Load Time is 0 for both shipments.

<!-- image -->

To build loads using these recommended shipments, the algorithm performs these steps:

1. The recommended shipment at 8:00 AM is processed. A load is opened for the recommended shipment with a ShipDate of 8:00 AM.
2. The recommended shipment at 11:00 AM is processed. The algorithm tries to load this recommended shipment on the already existing open load at 8:00 AM.
3. Loading fails on the existing open load because the AvailtoShipDate of the second recommended shipment is 11:00 AM.

Assume that the second recommended shipment has a buffer time of 5 hours. The recommended shipment at 11:00 AM can be loaded on the 8:00 AM truck, although the AvailtoShipDate criterion is violated.

