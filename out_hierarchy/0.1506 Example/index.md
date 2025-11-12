## 0.1506 Example :

<!-- image -->

In this example, there are three levels that is, for a given Finished Good (FG), supply flows from a plant (PL1) to warehouse (WH1) and to Distribution Centers (DC1 and DC2). CCPSW=1 for the SKU FG1@PL1, CCPPropagateSw=1 for FG@DC1, and CCPPropagateSw=0 for the SKU FG@DC2.

The network lead time is one day each from PL1 to WH1, WH1 to DC1, and WH1 to DC2. The RBO rule is NeedDate ascending. As shown in the above figure, the forecast order of quantity 200 for the SKU FG@PL1 on November 4 is processed first as per RBO rule and creates a Plan Order of quantity 200 to meet the forecast order demand.

Demand

150

1S0P

DD

150

PO

Supply

PP

PO

FO

CO

DD

PlanPurch

PlanOrder

ForecastOrder

CustmerOrder

Dependent Demand

CCPSW=0|

13-Nov 14-Nov CCPPropagateSw=0

Now, the customer order demand of quantity 100 for the SKU FG1@DC1 on November 6 is processed and places a distribution demand of quantity 100 for the SKU FG1@WH1, and this distribution demand places a distribution demand of quantity 100 for the SKU FG1@PL1. Since CCPPropagateSw=1 for the independent demand SKU FG1@DC1, the distribution demand at CCPSKU, that is, FG1@PL1, consumes the forecast. Then, it creates Plan Arrival of quantity 100 from PL1 to WH1 and then to DC1 with SchedShipDates as November 4 and November 5 respectively.

Now, the customer order of quantity 150 for the SKU FG1@DC2 on November 10 is processed and places a distribution demand of quantity 100 for the SKU FG1@WH1. This distribution demand places a distribution demand of quantity 100 for the SKU FG1@PL1. Since CCPPropagateSw=0 for the independent demand SKU, that is, FG1@DC2, the distribution demand created at PL1 does not consume the forecast and creates Plan Order of quantity 150 for the SKU FG1@PL1 to meet the distribution demand. Then, it creates a Plan Arrival of quantity 150 from PL1 to WH1 and then to DC2, with SchedShipDates as November 8 and November 9 respectively, to meet the customer order.

