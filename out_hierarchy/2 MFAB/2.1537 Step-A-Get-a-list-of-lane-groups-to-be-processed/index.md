## 2.1537 Step A: Get a list of lane groups to be processed

In Step A, the multi-pickup algorithm constructs a list of lane groups that must be processed based on the data search you specify. You can specify a data search using any column/UDC from the Sourcing table or any of the following tables related to Sourcing:

- l Network
- l Source SKU
- l Item
- l LaneGroup
- l Loc

All the following steps are run for every lane group/transportation mode combination in the userdefined list created in this step. The descriptions of these steps assume a single lane group/transportation mode combination.

