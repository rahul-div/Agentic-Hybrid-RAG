## 0.1082 Define scheduled receipts

A scheduled receipt is a production order that is assigned a due date. You can export plan orders that are confirmed for release to the Scheduling application or any finite capacity scheduling tool. The scheduling tool can schedule those orders differently. For example, the scheduling tool can use different resources from the ones used by ESP.

After the scheduling tool generates a detailed schedule for the plan orders, you can import the resulting scheduled receipts into ESP. ESP must know the resources the scheduling tool used, to remove the Resources on which it originally planned orders and consume capacity on the resources used by the scheduling tool.

The scheduling tool can use production methods that are more complex and detailed than those used by ESP. However, it is not necessary to define them in the ESP database. Instead, whenever you import scheduled receipts also import the resource load details associated with them.

You typically import scheduled receipts in the SchedRcpts table as part of a batch process. For more information, see the Supply Chain Planning and Optimization Installation/Administration Guide .

Note : When you import data into the SchedRecpts table, the entire table must contain up-to-date information before the Generate Master Plan process is run.

