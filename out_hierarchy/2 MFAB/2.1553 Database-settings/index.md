## 2.1553 Database settings

The following database tables and columns are used either directly in one of the Build Transportation Loads algorithms or in support of the Build Transportation Loads process:

- l In support of the Build Transportation Loads process, used by Plan and Deployment for calendarization:
- o PlanArriv:DepartureDate, DeliveryDate, and OrderPlaceDate columns
- o RecShip:DepartureDate, DeliveryDate, and OrderPlaceDate columns
- o Sourcing: LoadDur, UnloadDur, ArrivCal, and ShipCal columns
- o SKUPlanningParam:WorkingCal column
- o Network:TransCal, TransLeadTime
- l Used by the Build Transportation Loads load-building algorithms:
- o UOMtable
- o UOMCategory table
- o UOMCategoryConvFactor table
- o SourcingUOMConvFactor table
- o NetworkCap table
- o TransModeCap table
- o Item:DefaultUOM column
- o Network:MustGoDays, PrimaryLSDur, PrimaryLSRule, SecondaryLSRule, VendorMinRule, TransModeMinRule, LookAheadDays, LoadTolerance, and UseAltTransModeSw columns
- o Sourcing: PullForwardDur, UseLookAheadSw and SplitQty columns
- o DynDepSrc:Disc, LoadDur, ReviewCal, Sourcing, SplitQty, UnloadDur, and UseLookAheadSw columns
- o RecShip:MustGoSw columns
- o VehicleLoad:LoadSw columns
- o LaneGroup table
- o LaneGroupCap table
- o Network table
- o VehicleLoad:ConsolidatedLoadSeqnum, LaneGroupID, LaneGroupMinMetSw, LSRuleMetSw, MaxCapacityMetSw, ToleranceCapMetSw, TransmodeMinMetSw, and VendorMinMetSw columns
- o VehicleLoadLine:LBSource, MustGoQty, SchedArrivDate, SchedShipDate, SeqNum, and Sourcing columns

