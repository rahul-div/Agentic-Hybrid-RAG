## 0.388 View nodes

If the node pool is running or attempting to run, then you can view the status of each node. The following fields contain data about nodes for the selected node pool.

- l Node Alert : Only displays when a system alert occurs. An example is a node that fails to update its heartbeat within the required time. You can click the node alert icon to display the details.
- l Node ID : Unique ID of the node. A pool is a group of nodes.
- l Current Job ID : Job ID assigned to the node. When a node is not assigned to a job, the value is 0 (zero).
- l Process Name : Name of the process currently assigned to the node. When a node is not processing a job, this field is blank.
- l Node State : Status of the node:
- o NORMAL: Node is active and can accept jobs.
- o FINISH: Node has completed work on a job.
- o EXITIMMEDIATE: Node is shutting down.
- o EXITIMMEDIATECOMPLETED: Shut down complete.
- o KILL: Node is no longer active.
- o RESET: Node is reset due to failure. Usually indicates an error in processing.
- o FAILED: Node has failed. A node alert usually displays.
- o SHOULDFAIL: State in which failure is anticipated.
- l Last Heartbeat : Last time the nodes reported their status. This should be a recent date and time.

The only action that you can perform on this page is to cancel a node. When you cancel a node from a running node pool, the node pool manager attempts to create a replacement node.

