## 2.394 Publish To Instance Scenario

This field is enabled only if Live is selected from the Scenario drop-down list.

- l Select this check box to publish the output of the Generate Master Plan process to a scenario with the same name as the instance selected.
- o If a scenario by the same name as the instance selected exists, the application performs the following:
- n Unloads the data from this scenario.
- n Deletes the scenario records.
- n Loads the output records into the scenario after the Generate Master Plan process is run.
- o Otherwise, the application performs the following:
- n Creates a scenario by the same name as the instance selected.
- n Loads all mandatory tables.
- n Loads the output records to the scenario after the Generate Master Plan process is run.

Note : Generating the master plan through the Generate Master Plan process and loading the mandatory tables are run in parallel through different SRE nodes. If the requisite data is loaded into the scenario tables and the Generate Master Plan process is complete, the output is published to the corresponding scenario tables. The Job Status window shows the job status and trace for the Generate Master Plan process. It does not show the status of scenario loading.

- l Deselect this check box to publish the output to the Live scenario.

