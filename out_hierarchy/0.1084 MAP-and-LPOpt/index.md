## 0.1084 MAP and LPOpt

These solvers consider scheduled receipts as material supply on SchedRcpts:SchedDate.

The supply plan for the scheduled receipts is based on the scheduled receipt's details. Depending on the SchedRcptsDetail:QtyInRun , SchedRcptsDetail:QtyInQueue, and SchedRcptsDetail:QtyInMove column values, the requirement for BOM and the resource is decided. If the loading for the scheduled receipt is on the alternate resource or alternate material must be consumed when planning a scheduled receipt, the alternate resource's loading details can be provided using the ImpResLoadDetail and ImpDepDmdStatic tables.

The requirement for the primary and alternate BOM components and capacity requirements for the resources are determined by the planning engine.

