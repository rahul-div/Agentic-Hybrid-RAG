## 2.5 Priority Override example :

Attribute Base Priority Override Example

TABLE-1

Dmd

MFAB

FAB2 → FAB1

FAB3 → FAB1

TEST1

Wafer-In

Wafer-In

FAB1

FAB2

FAB3

Capacity

FAB1: 200

FAB2: 400

FAB3: 300

FAB1

FAB2

FAB3

TABLE-3

Wafer-Out

PROBE1

PROBE2

PROBE3

ASIC

Die

Cap: 1000

ASSY1

Cap: 200

Qty

500

500

SHIP

<!-- image -->

2

Chip\_ A

ASSY

ASSY2 → ASSY1

ASSY1 Only

Chip T

The above network describes a sample of the semiconductor supply chain which assembles two types of chips such as MEMS and ASIC that are assembled and tested to produce the final finished good.

Each type of chip have two production methods that is FAB and PROBE. All the production methods that is FAB, PROBE, ASSEMBLY and TEST have three alternates used to run the transformation.

Finally, the Finished Good (FG) is shipped to DC from the testing plant.

