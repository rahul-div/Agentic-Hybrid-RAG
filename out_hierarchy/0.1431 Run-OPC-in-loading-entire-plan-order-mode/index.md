## 0.1431 Run OPC in loading entire plan order mode

The Optimize Production Changeover process groups the ResLoadDetail by production family and loads the entire plan order quantity.

Note: For ProductionFamilyChangeOverOpt 3, when selecting the load for a family, the entire PO's load is loaded. As OPC works on ResLoadDetails primarily, and not PO, if a PO is split into multiple ResLoads, partial POs may be loaded in a family load in Opt 1 or 2. However, in Opt 3, OPC will pull the entire PO's load so that the current family load allocation is based on the PO's size and not the ResLoads.

