## 0.687 Subordinate Supersession

There may be situations in which you want to phase-out an older version of a subordinate item and phase-in the newer version. In this case, you want to use up excess inventory of the old subordinate item to satisfy the dependent demand of the new subordinate before creating new replenishments of the new subordinate. In many cases, the subordinates themselves may be finished goods that have independent demand (such as a gift pack that consists of a lotion and a body soap, where both the lotion and the body soap are themselves finished goods that have independent demand). In such a case, you have the option of using up the inventory of the older subordinate, to either satisfy only the independent demand of the new subordinate or both the independent and dependent demand of the new subordinate. You can do this by configuring the Supersession:DmdUsageRule to either 1 (All demand) or 2 (Independent demand, only), depending on your business needs.

To allow the old item to be used in place of the new item, you must set BOM:SupersedeSw = 0 and ensure that Supersession:DmdUsageRule is set to 1 (All demand).

If you do not wish to allow the old item to be used in place of the new item, you can do that by either setting BOM:SupersedeSw = 0 or by setting Supersession:DmdUsageRule= 2 (Independent demand, only). This setting does not allows for distribution demands to be seen as substitutable.

