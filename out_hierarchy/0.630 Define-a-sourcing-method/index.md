## 0.630 Define a sourcing method

Sourcing involves transfer of materials from one location to another.

Move

Process

TransM ode

Network

Sourcing

Supply

Method

<!-- image -->

To define a sourcing method, populate the following tables:

- l TransMode: Defines the transportation modes used when a master plan is created.
- l Network: Defines the following:
- o Lanes used for transportation
- o Transportation mode
- o Lead time for lanes
- l Sourcing: Defines the relationship between a transportation mode, lane, and item. Specify the arrival calendar in the Sourcing:ArrivCal column and the shipping calendar in the Sourcing:ShipCal column. The arrival calendar ensures that the plan arrival created by this sourcing method conforms to availability of the distribution lane.
- l SourcingRequirement: Defines the detailed steps and associated resources to move goods in a specific lane. For a sourcing method (SourcingRequirement:Sourcing), specify the sequence number (SourcingRequirement:StepNum) associated with the outhandling, transportation, and inhandling resource (SourcingRequirement:Res). For more information, see Define capacity constraints.

To add or edit values in these tables, use Flexible Editor. For more information, see Work with Flexible Editor pages.

