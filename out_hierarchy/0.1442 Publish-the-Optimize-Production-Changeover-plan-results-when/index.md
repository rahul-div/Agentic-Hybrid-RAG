## 0.1442 Publish the Optimize Production Changeover plan results when the PatternSW is set to 1

When the PatternSW on the CAL table is enabled, the Publish Optimal Production Changeover process, for both the publish and reset option, uses the ProductionFamily and ProductionFamilyLoad tables as input from the scenario you select in the FromScenario field of the process page and publishes the results into CALPATTERN and CALATTRIBUTE tables apart from the existing publish tables such as Cal, CalData, Res, ProductionStep, and ProductionFamilyResMap.

The Publish Optimal Production Changeover process performs the following tasks to help ESP respect the output of the Optimize Production Changeover process:

- l Creates new production capacity calendars with the &lt;simulation name&gt;\_&lt;original resource&gt;\_ &lt;production family&gt; convention and assigns them to the new resource (same name as the new calendar).
- l Deletes all calendar capacity starting from the Start Date until the Duration you specify in the Publish Optimal Production Changeover process page and inserts new calendar capacity based on the production family loaded on the specific date by creating new rows in the CalPattern and CalAttribute daily.
- o For each production family load record, the process inserts CalPattern record with CalPattern:StartDate equal to the ProductionFamilyLoad:Startdate (does not consider time stamp) and CalPattern:EndDate equal to next date.
- o Sets CalPattern:PatternSeqNum as seqnum for a family for each row. For this PatternSeqNum, there will be one entry in the CalAttribute table.
- o Sets CalPattern:Pattern always equal to 2 (Day) for all the rows.

