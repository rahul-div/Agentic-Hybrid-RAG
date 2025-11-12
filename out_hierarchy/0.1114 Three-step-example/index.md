## 0.1114 Three step example

In this example, the planned order uses a ProductionMethod with three steps, consuming Resources 1, 2, and 3. In all steps, the Fixed Resource Requirement is 0.

Order quantity: 1000

Need Date: May 10 18:00

Production rate of the three steps in this production method:

- l Step 1: 1
- l Step 2: 0.5
- l Step 3: 0.359

Enterprise Supply Planning calculates the load on each resource as

= 1000

1

Resource R3

Resource load: 2800

R1load = 1000

= 1000

1000

0.5

R2 load =

•= 2000

daily capacity

R3 load =

800

<!-- formula-not-decoded -->

600

400

200

The daily capacity of each resource is specified by the Res:Cal associated with the resource, in CalData:Avail. The capacity for these three Resources is:

| Resource   |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |   Capacity on each calendar day |
|------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|---------------------------------|
| Resource   |                               1 |                               2 |                               3 |                               4 |                               5 |                               6 |                               7 |                               8 |                               9 |                              10 |
| R1         |                             300 |                             300 |                             200 |                             200 |                             300 |                             400 |                             500 |                             500 |                             300 |                             300 |
| R2         |                             800 |                             500 |                             800 |                             800 |                             500 |                             600 |                             800 |                             800 |                             500 |                             500 |
| R3         |                             100 |                             400 |                             400 |                             700 |                             300 |                             400 |                             500 |                             700 |                             800 |                             800 |

In this example, the load must consume capacity from more than one time bucket. The following figures illustrate how the system determines the minimum loading time-actual calendar dates when load is placed on each resource.

Starting at the Need Date and working backward, the load of 2800 consumes capacity on R3.

<!-- image -->

The minimum loading time on R2 must end no later than the beginning of the loading time on R3. The load of 2000 consumes capacity on R2.

Minimum loading time starts:

56/2000 12:00

Need Date:

5/10:2000 18:00

Resource R2

Resource R1

Resource load: 2000

Resource load: 1000

daily capacity daily capacity

800

600

800

400

600

200

400

200

