## 0.1100 VehicleLoadLines planning without sourcing

Even if the VehicleLoadLine:Sourcing value does not match with the Sourcing:Sourcing value, it is read by engine and planned by the MAP and LPOpt solvers. These VehicleLoadLines (VLLs) do not depend on the Sourcing data. Irrespective of Souring exits or not between a source and destination, the VLLs are planned.

Circularity is supported in VehicleLoadLine but not in Sourcing. For example, consider you have a VehicleLoadLine for ITEM:Item1 with Source:DC to Dest:RDC and another VehicleLoadLine for ITEM:Item1 with Source:RDC to Dest:DC. The VLLs are considered and planned by the MAP and LPOpt solvers for this item.

