## 2.1562 Load Manager search overview

Load Manager allows you to select, or search for data based on the sourcing view that includes the Sourcing and DynDepSrc tables. Using the search criteria, it retrieves data from the Sourcing view to determine the group of recommended shipments that are associated with your data selection. A group consists of a source, destination, and transportation mode.

When the group or groups have been determined, Load Manager retrieves data from the RecShip and VehicleLoad tables for the selected group.

Note : To display the recommended shipments that are not assigned, you must run the Deployment or Calculate Network Rebalancing Recommended Shipment process.

The first lane retrieved from the database is the default current lane. If you want to change the current lane , you can click the Go To or Next Lane links at the top of the page for Multipick up loads. For Point to Point load, click on the lanes displayed on thefrom the Lane Selection Pane.

Manage multi-pickup vehicle loads

Run the Build Transportation Loads process with the Multi-pickup option to create vehicle loads recommended shipments that exist between multiple sources and a destination but belong to the same lane group.

You can review and revise them using the Load Manager. You can also use Load Manager to create vehicle loads manually and fill them with recommended shipments.

CAUTION : In Load Manager, all actions are carried out in the memory, until you commit your data to the database.

