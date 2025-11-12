## 0.1109 Calculate the lead time and start date for supplies

The Calculate Master Plan process calculates the start date as the scheduled completion date minus the lead time.

order quantity minimum resource loading time = -

resource load resource capacity

resource load = Production Step : ProdRate + ProductionStep: FixedRe sRe 4

For a manufacturing order (planned order or scheduled receipt whose Supply Source is Manufacturing), the lead time is:

ProductionMethod:LeadTime + SKUPlanningParam:BufferLeadTime (if the Buffer Lead Time switch is checked on the process page)

For a transfer order (planned arrival or vehicle load line), lead time is calculated as:

Network:TransLeadTime + Network:LoadTime + Network:UnloadTime +

SKUPlanningParam:BufferLeadTime (if the Buffer Lead Time switch is selected on the Calculate Master Plan process page)

For a supply order, the Start Date is calculated as:

(scheduled finish date - the order lead time)

where the scheduled finish date is one of the following:

- l PlanOrder:SchedDate
- l PlanArriv:SchedArrivDate
- l VehicleLoad:ArrivDate for the load associated with a vehicle load line
- l SchedRcpts:SchedDate

