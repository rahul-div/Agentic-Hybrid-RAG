## 2.681 Forecast Order Import Manager process

This process is used to import the incremental forecast data from SIM\_FCSTORDER to an incremental scenario. This process fetches the forecast data in the SIM\_FCSTORDER table for the selected simulation and executes a distributed call to all the RMI Nodes launched with the services Demand Supply MDAP RMI and AgileWorkbench RMI . The incremental forecast import will be executed for all the records on all these RMI instances. Based on the SKUs configured on each instance, the forecast will be imported to the respective instance. There will not be any overlap of the SKUs between the multiple instances as

Incremental

Forecast

Delete SIM\_FCSTORDER

Records for the simulation

Incr Import

Action

ACT-US

Agile-RMI

mandated by the multi-instance support in Agile Workbench. In case the forecast order identified by ITEM-at-LOC-SEQNUM is already present then the quantity, date and priority will be modified, and if the same does not exist then a new forecast record will be added. The plan specification will be added along with the incremental import for all the forecast records. What If plan for the simulation will be executed only if the option is selected in the process page. The complete architecture is as follows:

Forecast Order Import

IMPORT

<!-- image -->

The following options are available on the process page:

- l Scenario : This option is used to select the incremental scenario in which the incremental forecast data should be imported from the SIM\_FCSTORDER table to the incremental scenario.
- l Cleanup Records : This is used to clean the records from the SIM\_FCSTORDER on successful execution of the incremental import process. By default this is disabled.
- l Plan Imported Forecast Orders : This is used to execute What If on the incrementally imported forecast in the incremental simulation. By default this is enabled.

