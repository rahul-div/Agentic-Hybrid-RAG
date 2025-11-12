## 2.1524 Step C: Get and sort transportation modes

After the system retieves and sorts the recommended shipments, it must process them to attempt to build loads using one transportation mode at a time. To determine the transportation mode to try first, the system uses the value in Network:Rank in decreasing order (from highest priority to lowest). The highest priority has the lowest value. If two or more rows in the Network table (with the same source/destination but different transportation modes) have the same priority, the system sorts the transportation modes in the order of decreasing transportation lead time. If lead times are also the same, it sorts by increasing alphabetical order of the transportation modes.

