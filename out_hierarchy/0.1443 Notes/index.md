## 0.1443 Notes :

- l For Agile Workbench when the Publish Optimal Production Changeover process is completed, run the Define Startup Parameters process to update ProcessRes table so that Agile Workbench identifies these OPC resources.
- l When production capacity calendar is defined (for example, with capacity every Monday) and when SRE property for ESP.GenerateMasterPlan.Map: CalZeroEntriesSw is set to 'off' (default option), then MAP considers the capacity for entire week and the resource loads can be anywhere in the week (from current Monday until next Monday). However, Optimal Production Changeover process does not recognize above property in the current release and considers all the capacity on Monday only. Hence, when MAP and OPC is used, set ESP.GenerateMasterPlan.Map: CalZeroEntriesSw to 'on'.

