## 0.1445 Delete the Optimize Production Changeover plan results

Run the Publish OPC process in delete mode to delete the new published data (depending upon the search provided) created by the Publish OPC process in the publish mode. This performs the following tasks:

- o Sets CalPattern:Rank equal to 2 for the CalPattern records inserted for ProductionFamily loads with value in the CalAttribute equal to ProductionFamilyLoad:AllocCap.
- o Sets CalPattern:Rank equal to 1 for the CalPattern records inserted for the duration outside the duration set on the Publish OPC process page with value in the CalAttribute equal to maximum capacity defined in the primary calendar.
- o Sets CalPattern:Rank equal to 1 for the CalPattern records inserted for the entire duration set on the Publish OPC process page with value in the CalAttribute equal to 0.
- o Sets the CalAttribute:Attribute always equal to 6(Avail).
- o Sets the CalAttribute:StartTime always equal to 0 and EndTime always equal to 1440.

- l Deletes the resource loads and exceptions for the resource, production steps, their respective resources, production capacity calendars and capacities created by the process in publish mode.
- l Deletes the data from ProductionFamilyResMap which is a system table, and the changeover loss records from the ResLoadDetail table created by the Publish process in publish mode.

The Publish OPC process in publish mode creates a new production step with a parallel dependent resource just before the critical resource production step. It also increases the production step number of the critical resource by 1. When you run the Publish OPC process in delete mode, the original production step numbers of all resources are restored.

