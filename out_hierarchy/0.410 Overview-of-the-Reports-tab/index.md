## 0.410 Overview of the Reports tab

The Reports tab provides parallel run and distribution of services from the Platform server. A service is a specific task that performs actions that are usually data or algorithm-intensive.

When you request a service, the Reports tab runs a job by assigning nodes to that service. The nodes run on a pre-configured node pool manager. You can use Process Manager to monitor the progress of a running job and see the nodes that are in use. One node pool can run one or more services and one service may run one or more node pools.

As jobs complete and nodes become available, they are assigned to run other jobs in the queue. Jobs are processed in the order in which they are received in the queue. You can use Process Manager to change the priority of jobs.

Reports help administrators view schema details and analyze SRE job performance.

