## 0.1374 Supply hold time

Due to the production process, quality control, or inspection requirements, certain items are held at a location for a fixed time (supply hold time or buffer lead time). When planning, this time is added to the lead time of the supply method for the SKU.

In SKUPlanningParam:BufferLeadTime, enter the time for which you want to hold the SKU. Depending on the supply method defined for the SKU, SKUPlanningParam:BufferLeadTime is added to the lead time of the production, purchase, or sourcing method. If there are multiple supply methods defined for the SKU, SKUPlanningParam:BufferLeadTime is added to the lead time of each supply method.

For scheduled supplies, if the start date (SchedRcpts:StartDate and SchedRcptsDetail:StartDate) of the scheduled supply is defined, the ResLoadDetail:SchedDate is calculated considering SKUPlanningParam:BufferLeadTime. If the scheduled date (SchedRcpts:SchedDate and SchedRcptsDetail:SchedDate)of a scheduled supply is defined, ResLoadDetail:WhenLoaded is calculated considering SKUPlanningParam:BufferLeadTime.

Note : For a destination SKU, if the corresponding sourcing method has an in-handling resource and if SKUPlanningParam:BufferLeadTime is defined, ResLoadDetail:WhenLoaded must be populated without considering the buffer lead time because in-handling happens before supply hold happens. But, in this case ResLoadDetail:WhenLoaded is populated after the buffer lead time is added to the sourcing method's total lead time.

