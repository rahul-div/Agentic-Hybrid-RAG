## 2.372 Consider Storage During Supply Hold

If the Consider Storage during SupplyHold check box is selected, for all SKUs where storage is modelled in StorageRequirement, the process verifies if there is a valid BufferLeadTime in SKUPlannningParam. If the BufferLeadTime is greater than zero, the value is sent to the planning engine separately and BufferLeadTime is not added to any of the supply method's (for the SKU) lead time. For all SKUs for which storage and BufferLeadTime are modelled, the process verifies is there is any inventory, SKU:OH, PurchOrder, SchedRcpts, VehiclelLoadLine, FirmPlanOrder, FirmPlanPurch, or FirmPlanArriv modelled. If so, the BufferLeadtime value is subtracted from the corresponding SchedDdate, SchedArrivDate, AvailDate, or OHPostDate and the new calculated values are sent to the planning engine as the WIP SchedDate. By default, the Consider Storage during SupplyHold check box is not selected.

If the Consider Storage during SupplyHold check box is selected, there are no records in StorageRequirement and SkuPlanningParam:BufferLeadTime is specified, the process uses the conventional approach of adding BufferLeadTime to the supply method's lead time.

