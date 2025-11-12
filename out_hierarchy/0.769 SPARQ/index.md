## 0.769 SPARQ

In product substitution, the supply consumption rule is to consume the main inventory first, then main fresh production, then substitute inventory, then substitute fresh production. When products are Phased-In and Phased-Out (PIPO), the supply consumption rule should consume the phase-out item inventory first and then consume all the production capacity for the phase-out item, then consume the phase-in item inventory and then plan fresh production for the phase-in item even though the demand is on the phase-in item.

The PIPOSW column in SKUPlanningParam table is used to indicate whether an item participates in Phased-in or Phased-out operation. This switch must be enabled on the finished goods level for both the Phase-in and Phase-out SKUs so that it can traverse upstream till the end.

The constraint for a demand is always reported on the primary path inclusive of the Sourcing and Supersession.

Inv 10

RM1@PLANT

Inv 60

RMX@PLANT

Inv 20

Supply=20

RM2@PLANT

Inv 60

RMX@PLANT

Inx 30

RM3@PLANT

Inx 60

RMX@PLANT

F1@PLANT

F1@RDC

F1@DC

<!-- image -->

