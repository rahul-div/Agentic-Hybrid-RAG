## 0.413 Overview of Service Runtime Environment

The Platform Service Runtime Environment (SRE) provides parallel run and distribution of services from the Platform Server. A service is a specific task that performs actions, that are usually data- or algorithmintensive.

When you request a service, the SRE runs a job by assigning nodes to that service. The nodes run on a pre-configured node pool manager. As a job runs, you can use Process Manager to monitor its progress and see the nodes that are in use. One node pool can run one or more services and one service may run on one or more node pools.

As jobs complete and nodes become available, the SRE assigns available nodes to run other jobs in the queue. Jobs are processed in the order in which they are received in the queue. You can use the Process Manager to change the priority of jobs.

