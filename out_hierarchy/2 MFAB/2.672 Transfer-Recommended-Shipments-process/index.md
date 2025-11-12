## 2.672 Transfer Recommended Shipments process

The Transfer Recommended Shipments process is used to convert the recommended shipments to vehicle loads or to plan arrivals, as required.

This process needs to be run:

- l After the Calculate Network Rebalancing Recommended Shipment process is run, to convert the recommended shipments to vehicle loads, so that the Generate Master Plan process considers these as input. For this, you need to select Vehicle Loads from the Transfer To option while running the process.
- l After the Build Transportation Loads process is run, to clean up the plan arrivals and make them exactly same as recommended shipments, since the BTL process converts some of the recommended shipments to vehicle loads. This is done to prevent the duplication of vehicle loads with plan arrivals. For this, you need to select Plan Arrivals from the Transfer To option while running the process.

