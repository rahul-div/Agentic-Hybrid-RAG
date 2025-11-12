## 2.4 Attribute Values and Matching Logic Use Cases :

ASIC

ASSY1

TABLE-1

Dmd AFAB

Speed

FAB1

2 ANY

&gt; 6000

&gt; 4000

TEST1

APROBE

MFAB

PRB1|

FAB2

PRB2 / PRB3 FAB3

Qty

500

500

- l WIP Lots without Attribute Defined : These WIP lots can be used to satisfy demands with any attribute value on any attribute. For example,

Demand has requirement for MFAB = FAB2 and AFAB = FAB1

Lot1: MFAB = FAB1; No AFAB attribute

Lot2: MFAB = FAB2; No AFAB attribute

Lot3: MFAB = FAB2; AFAB = FAB1

Lot4: No Attributes defined

Demand will match Lot2, Lot3 and Lot4

- l ANY as an Attribute value for a Demand : This will in turn match any attribute value on the supply side for that attribute. For example,
- l Empty Attribute Value on Demand : This will match only empty attribute lots on Supply. For example,

Demand has requirement for MFAB = FAB1 and AFAB = ANY

Lot1: MFAB = FAB1; AFAB = FAB1

Lot2: MFAB = FAB1; AFAB = FAB2

Lot3: MFAB = FAB2; AFAB = FAB1

Lot1: MFAB = FAB1; AFAB = FAB1

Lot2: MFAB = FAB1; AFAB = FAB2

Lot3: MFAB = FAB2; AFAB = FAB1

Demand will match Lot1 and Lot2

Demand has Requirement for MFAB = FAB1 and No attributes defined on AFAB

Lot1: MFAB = FAB1; AFAB = FAB1

Lot2: MFAB = FAB1; No AFAB Attribute

Lot3: MFAB = FAB2; No AFAB Attribute

Lot4: MFAB = No MFAB Attribute; AFAB = FAB2

Demand will match only Lot2

