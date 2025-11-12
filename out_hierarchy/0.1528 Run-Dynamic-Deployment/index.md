## 0.1528 Run Dynamic Deployment

To run Dynamic Deployment (Calculate Network Rebalancing Recommended Shipment process), set the following options on the Calculate Network Rebalancing Recommended Shipment process.

- l Duration
- l Consume Option
- l Respect Fairshare
- l Alternate Sourcing Penalty

After you set the process options for Dynamic Deployment, select the items you want Dynamic Deployment to process from the Manage searches and Scenarios pages. see Manage searches and Scenarios page.

For each item in the search:

- l If Item:DynDepOption = 2, Dynamic Deployment processes the entire item family if at least one source SKU generates Exception 0039 (Limited stock available, allocation strategy used). Dynamic Deployment resolves shortages for destination SKUs within the item family by generating recommended shipments from sources with surplus inventory for the lowest cost.
- l If Item:DynDepOption = 3, Dynamic Deployment processes the item regardless of exceptions.
- l If Item:DynDepOption = 1, Dynamic Deployment does not process the item, even if there is a shortage at some location for this item family.

Dynamic Deployment writes the recommended shipments that it creates to the RecShip table. It sets values for following columns:

- l NeedShipDate: Same as the SchedShipDate. If Dynamic Deployment determines that arriving late is more cost effective than finding a faster mode of transportation, this date may result in late delivery even though product is available to be shipped earlier.
- l NeedArrivDate: Same as the SchedArrivDate.
- l AvailToShipDate: Date when the surplus is available at the source chosen by Dynamic Deployment for creating recommended shipments. If a recommended shipment was scheduled despite a shortage remaining at the source SKU, then the AvailToShipDate is the same as SchedShipDate.
- l Type: 3 (Dynamic Deployment).
- l Transmode: The transportation mode from DynDepSrc:Transmode.
- l Qty: The quantity of the shipment.

