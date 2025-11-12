## 2.1542 Step F: Verify that each load meets load satisfaction criteria

After processing all MustGo recommended shipments for the current transportation mode in Step E, the system verifies the loads that were created in that step to determine if they meet the load satisfaction criteria. The load satisfaction criteria are set by you in the LaneGroup:PrimaryLSRule and SecondaryLSRule columns provide the basis for determining whether the current load is acceptable. The PrimaryLSRule is used for all loads created by the algorithm whose ship dates fall within the Build Transportation Loads option Dispatch Date + LaneGroup:PrimaryLSRule. The SecondaryLSRule is used for all loads created by the algorithm whose ship dates fall outside the Build Transportation Loads option Dispatch Date + LaneGroup:PrimaryLSDur. Resolution strategies such as the use of look-ahead recommended shipments and alternate transportation modes are only used if loads do not meet the load satisfaction criteria. PrimaryLSRule and SecondaryLSRule both provide the same load satisfaction criteria settings, as follows:

- l 1 - None
- l 2 - Meet Only LaneGroup Minimum (see LaneGroup:LaneGroupMinRule)
- l 3 - Meet Only Transmode Minimum (see LaneGroup:TransModeMinRule)

- l 4 - Meet only Capacity Tolerance (see LaneGroup:LoadTolerance)
- l 5 - Meet LaneGroup Minimum and Transmode Minimum
- l 6 - Meet LaneGroup Minimum and Capacity Tolerance
- l 7 - Meet Transmode Minimum and Capacity Tolerance
- l 8 - Meet LaneGroup Minimum, Transmode Minimum and Capacity Tolerance
- l 9 - Meet Full Capacity

Note : In the case where the PrimaryLSRule specified is 9 (Meet Full Capacity), the Build Transportation Loads process loads the look ahead recommended shipments in a multiple of the specified split quantity (Sourcing:SplitQty), as long as the total load quantity does not exceed the full capacity for any of the units of measure (UOM) defined in TransModeCap:MaxCap.

You can specify, for example, that a load is acceptable only if both the LaneGroup Minimum and Transmode Minimum have been met. For some other lane group, the load may be acceptable if the LaneGroup Minimum alone is met.

- l If the system determines that the current load meets the specified load satisfaction criteria, it writes the outputs to the database, Step J.
- l If the system determines that the current load does not meet the load satisfaction criteria, it verifies that it can use look-ahead recommended shipments, Step G.

