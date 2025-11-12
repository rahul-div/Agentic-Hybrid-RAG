## 2.1522 Look-ahead recommended shipments

Look-ahead recommended shipments are those that are loaded to maximize vehicle load capacity utilization. MustGo recommended shipments are first loaded on a vehicle load line, and then the unused capacity of that load line is filled with look-ahead recommended shipments.

A look-ahead recommended shipment has a RecShip:OrderPlaceDate that is less than or equal to the Build Transportation Loads option Dispatch Date + Network:MustGoDays + Network:LookAheadDays. You can specify a value for LookAheadDays at both the Network level and the process option level. If the value in Network:LookAheadDays is blank, the system uses the process option Look Ahead Duration as the default.

