## 0.459 Notes :

- l A scenario can be deleted only by the user who has created it. If you try to delete a scenario that is not created by you, a message is displayed.
- l The user defined simulation data for a scenario is stored in the SIM\_* UDT table. If SIM\_* UDT table is not defined for a UDT, an error is displayed when you delete the scenario. For a new UDT table, SIM\_* UDT table must be created in the system and run enroll\_UDT utility with SIM options.

