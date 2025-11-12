## 0.1440 Notes :

- l Irrespective of the selected To Scenario (selected in the Scenario field at the top of the process page), the Cal and CalData data is written only to the Live table. Therefore, when a user deletes that particular scenario from scenario manager at a later point of time, the Cal and CalData remain undeleted in the Live table.
- l If OPC and Publish OPC duration is less than the solver (Deep Tree/LPOpt/ MAP) Plan duration then in some cases, few production families may not be loaded in OPC results as resloaddetails of those production families is beyond the OPC duration. Accordingly, Publish OPC creates zero capacity for such ProductionFamily in said Publish OPC duration.

Example: If SIM\_Res\_F1, SIM\_Res\_F2, and SIM\_Res\_F3 are the new calendars created (using the &lt;simulation name&gt;\_&lt;original resource&gt;\_&lt;production family&gt; convention), the following records are added to the CalData table:

| Cal        | Eff   |   Avail |   Opt |
|------------|-------|---------|-------|
| SIM_Res_F1 | 3/3   |    3000 |     6 |
| SIM_Res_F1 | 3/4   |       0 |     6 |
| SIM_Res_F2 | 3/4   |    2000 |     6 |
| SIM_Res_F2 | 3/5   |       0 |     6 |
| SIM_Res_F3 | 3/5   |    3000 |     6 |
| SIM_Res_F3 | 3/6   |       0 |     6 |

On 3/3, the production family F1 has ProductionFamily: AllocCap of 3000 on Res resource, so Avail of Res\_F1 calendar is set to 3000 and Opt is set to 6 to show availability.

On 3/4, the ProductionFamily: AllocCap of F1 is 0. Therefore, Avail of Res\_F1 calendar is set to 0. The same logic is followed through out the example.

- l A production step with the new resource is added (for the SKUs belonging to the production families whose data is being published) as a parallel dependent step to the original production step of the original resource in the ProductionStep table. The new parallel dependent production step's StepNum is set to the original production step's StepNum and the original production step's StepNum is increased by 1.

Example: The results of ProductionStep table:

| Item   | Loc   | Res        |   StepNum |   NextStepTiming | ProductFamily   |
|--------|-------|------------|-----------|------------------|-----------------|
| X      | A     | SIM_Res_F1 |         1 |                3 | F1              |
| X      | A     | Res        |         2 |                1 | F1              |
| Y      | A     | SIM_Res_F2 |         1 |                3 | F2              |
| Y      | B     | Res        |         2 |                1 | F2              |
| Z      | C     | SIM_Res_F3 |         1 |                3 | F3              |
| Z      | C     | Res        |         2 |                1 | F3              |

Running Publish OPC process in publish mode will create the capacity for the resources after a day.

