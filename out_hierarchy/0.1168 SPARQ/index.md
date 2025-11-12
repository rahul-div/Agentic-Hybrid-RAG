## 0.1168 SPARQ

SPARQ reads the ProcessSeqNum value from the CustOrderStatus / FcstOrderStatus tables as the priority, so that if it is used as an incremental solver, then its in line with the priority followed by the base solver.

In absence of this data or the value of this is "0", SPARQ uses the CustOrder:PrioritySeqNum, FcstOrder:PrioritySeqNum, and StockOrder:PrioritySeqNum values to set the priority for the demands. These fields are populated by the Calculate Rules Based Priority process.

If the value of PrioritySeqNum is "0", SPARQ uses the CustOrder:Priority, FcstOrder:Priority, and StockOrder:Priority values to set the priority for the demands.

